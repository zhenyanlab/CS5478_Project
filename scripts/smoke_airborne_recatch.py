"""Verify airborne loss, recatch and 12 s secure hold using the existing Plan C Oracle.

Builds its own initial state. Recovery begins at the impact boundary, BEFORE
full detachment: this is an early-recovery diagnostic, not a test of a policy
triggered only after detachment. Uses privileged observations, not a trained
policy. Does not claim SUCCESS_NEW or successful nominal handoff.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from data_generation.oracles.plan_c.dynamic_catch import CatchParams, dynamic_catch_sequence
from data_generation.oracles.plan_c.expert_search import build_physical_root, run_stage1_catch_and_lift
from data_generation.oracles.plan_c.future_trajectory import hold_action, launch_ball, pad_bilateral
from data_generation.oracles.plan_c.interception import rebuild_settled_root
from envs.outcomes.ground_drop import arm, latched
from envs.outcomes.horizon_outcome import nominal_verify
from envs.simulation.ground_sim import make_ground_sim
from envs.simulation.yaml_config import load_yaml
from envs.step_legal import step_legal
from training.recovery_execution import restore_ballistic
from visualization.camera import mjv_camera_from_preset


def contact_counts(sim):
    """Count actual object contact records, including palm/arm, not just pad force."""
    model, data = sim.model, sim.data
    counts = {"robot_contacts": 0, "ground_contacts": 0, "ball_contacts": 0}
    for c in data.contact:
        bodies = [int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])]
        if sim.ids.object_body not in bodies:
            continue
        other = bodies[1] if bodies[0] == sim.ids.object_body else bodies[0]
        if other == sim.ball_body:
            counts["ball_contacts"] += 1
        elif other == 0:
            counts["ground_contacts"] += 1
        else:
            counts["robot_contacts"] += 1
    return counts


def replay(root, actions, output: Path, *, render=False, hold_steps=600):
    """Continuous pre-impact -> impact -> catch -> hold; no mid-run state restore."""
    sim, _ = make_ground_sim()
    pre = rebuild_settled_root(sim, root["cfg"])
    assert pre["bilateral"], pre
    t0 = float(sim.data.time)
    rows, frames = [], []
    stage = "IMPACT"
    dt = float(sim.model.opt.timestep)
    original_step = mujoco.mj_step
    renderer = mujoco.Renderer(sim.model, height=480, width=640) if render else None
    camera = mjv_camera_from_preset({
        "lookat": [0.48, 0.0, 0.48], "distance": 1.15,
        "azimuth": 115, "elevation": -15,
    })

    def observe(model, data, *args, **kwargs):
        original_step(model, data, *args, **kwargs)
        if data is not sim.data:
            return
        pb = pad_bilateral(sim)
        row = {
            "t": float(data.time) - t0, "stage": stage,
            **contact_counts(sim), "bilateral": int(pb["bilateral"]),
            "fn_left": float(pb["fnL"]), "fn_right": float(pb["fnR"]),
            "object_z": float(data.xpos[sim.ids.object_body][2]),
        }
        rows.append(row)
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        if renderer is not None and (len(rows) - 1) % 10 == 0:
            renderer.update_scene(data, camera=camera)
            picture = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, 640, 42), fill=(15, 20, 25))
            label = "DETACHED" if not row["robot_contacts"] else ("GRIPPED" if pb["bilateral"] else "CONTACT")
            draw.text((12, 6), f"{row['t']:.3f}s  {stage}  {label}", fill="white")
            draw.text((12, 24), "Plan C Oracle | physics replay | no trained policy", fill="white")
            frames.append(np.asarray(picture))

    try:
        with patch("mujoco.mj_step", observe):
            launch_ball(sim, **{k: root["cfg"][k] for k in ("speed", "approach", "offset", "z_off")})
            arm(sim)
            while sim.data.time < root["snap"]["time"] - 1e-9:
                step_legal(sim, hold_action(1.0))
            root_error = float(np.max(np.abs(sim.data.qpos - root["snap"]["qpos"])))
            assert root_error < 1e-9, {"root_reconstruction_error": root_error}
            contacts_at_recovery_start = contact_counts(sim)["robot_contacts"]
            recovery_start = float(sim.data.time) - t0
            stage = "RECATCH"
            for action in actions:
                step_legal(sim, action)
            stage = "SECURE HOLD"
            for _ in range(hold_steps):
                step_legal(sim, hold_action(1.0))
    finally:
        if renderer is not None:
            renderer.close()

    output.mkdir(parents=True, exist_ok=True)
    with (output / "contacts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gaps, start = [], None
    for row in rows:
        free = row["robot_contacts"] == 0 and row["ground_contacts"] == 0
        if free and start is None:
            start = row["t"] - dt
        if not free and start is not None:
            gaps.append({"start": start, "end": row["t"] - dt, "seconds": row["t"] - dt - start})
            start = None
    if start is not None:
        gaps.append({"start": start, "end": rows[-1]["t"], "seconds": rows[-1]["t"] - start})
    hold = [r for r in rows if r["stage"] == "SECURE HOLD"]
    report = {
        "root_reconstruction_error": root_error,
        "recovery_start_s": recovery_start,
        "robot_contacts_at_recovery_start": contacts_at_recovery_start,
        "fully_detached_before_recovery": contacts_at_recovery_start == 0,
        "initial_bilateral": pre["bilateral"],
        "ball_impact_observed": any(r["ball_contacts"] for r in rows),
        "contact_free_gaps": gaps,
        "max_contact_free_s": max((g["seconds"] for g in gaps), default=0),
        "ground_contact_samples": sum(r["ground_contacts"] > 0 for r in rows),
        "ground_drop": bool(latched(sim)),
        "hold_s": len(hold) * dt,
        "hold_bilateral_fraction": sum(r["bilateral"] for r in hold) / max(len(hold), 1),
        "final_bilateral": bool(rows[-1]["bilateral"]),
        "min_object_z": min(r["object_z"] for r in rows),
        "final_object_z": rows[-1]["object_z"],
        "physics_samples": len(rows),
    }
    (output / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if render:
        for name, selected, fps in (
            ("airborne_recatch.mp4", frames, 50),
            ("recatch_slow_5x.mp4", frames[:100], 10),
        ):
            imageio.mimwrite(output / name, selected, fps=fps)
            with imageio.get_reader(str(output / name)) as reader:
                assert reader.count_frames() == len(selected)
                assert reader.get_data(len(selected) - 1).shape == (480, 640, 3)
        imageio.imwrite(output / "final.png", frames[-1])
        if gaps:
            longest = max(gaps, key=lambda g: g["seconds"])
            idx = min(len(frames)-1, round((longest["start"] + longest["end"]) / 2 / 0.02))
            imageio.imwrite(output / "detached.png", frames[idx])
    return report


def verify_report(report):
    assert report["initial_bilateral"] and report["ball_impact_observed"], report
    assert report["max_contact_free_s"] >= 0.02 - 1e-9, report
    assert report["ground_contact_samples"] == 0 and not report["ground_drop"], report
    assert report["hold_s"] >= 12.0 and report["hold_bilateral_fraction"] == 1.0, report
    assert report["final_bilateral"], report


def run(output: Path, *, render=True, repeats=3):
    cfg = load_yaml(ROOT / "config/simulation/airborne_recatch_smoke.yaml")
    sim, _ = make_ground_sim()
    root = build_physical_root(sim, cfg["impact"])
    assert root is not None, "Failed to construct physical impact root"
    catch = dynamic_catch_sequence(sim, root["snap"], root["ref"], CatchParams(**cfg["catch"]))
    assert catch["mechanism"] == "FULL_DETACH_ACTIVE_RECATCH", catch["mechanism"]
    stage = run_stage1_catch_and_lift(sim, root["snap"], root["ref"], catch)
    assert stage["ok"], stage["reason"]
    output.mkdir(parents=True, exist_ok=True)
    actions = np.asarray(stage["stage1_actions"], dtype=np.float32)
    assert actions.shape[1] == 7 and np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1.0
    np.savez_compressed(output / "recovery_actions.npz", actions=actions)
    reports = []
    for i in range(repeats):
        report = replay(root, actions, output / f"replay_{i+1}", render=render and i == 0)
        reports.append(report)
        print(f"REPLAY {i+1}: {json.dumps(report)}", flush=True)
        verify_report(report)

    # Same initial state, no recovery: must demonstrate why recatch is needed.
    sim, _ = make_ground_sim()
    restore_ballistic(sim, root["snap"])
    arm(sim)
    for _ in range(100):
        step_legal(sim, hold_action(1.0))
        if latched(sim):
            break
    baseline = {"ground_drop": bool(latched(sim)), "final_bilateral": pad_bilateral(sim)["bilateral"]}
    assert baseline["ground_drop"], baseline

    # Report downstream handoff separately; secure-hold success does not imply it.
    sim, _ = make_ground_sim()
    restore_ballistic(sim, root["snap"])
    arm(sim)
    for action in actions:
        step_legal(sim, action)
    nominal = nominal_verify(SimpleNamespace(sim=sim), root["ref"])
    result = {
        "scope": "early Plan C recovery, followed by airborne detach, recatch and 12-second secure hold",
        "post_detachment_trigger_verified": all(r["fully_detached_before_recovery"] for r in reports),
        "trained_policy": False, "SUCCESS_NEW": None, "precision_evaluated": False,
        "mujoco": mujoco.__version__, "replays": reports, "without_recovery": baseline,
        "nominal_handoff": {k: nominal[k] for k in ("reason", "success", "nominal_elapsed")},
        "initialization": "Repository near-end airborne grasp placement followed by physical settling; no state edits after ball launch",
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/airborne_recatch_smoke")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args.output, render=not args.no_render, repeats=args.repeats)
