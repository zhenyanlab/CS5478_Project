"""Strict, continuous controlled-release curriculum (not a ball-impact benchmark).

The object is seated only during initialization. After opening starts, all state
evolution uses step_legal: no teleportation, snapshot restore or disabled ground.
Recovery is gated on 20 ms of zero object/robot AND zero ground contacts. A
learned 3-D translation policy closes the gripper; after 100 ms of uninterrupted
bilateral grip a shared fixed controller holds it. Success requires 12 continuous
seconds of bilateral grip, checked at every 2 ms physics step.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers.recovery.action_map import TAU_SECURE
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.future_trajectory import hold_action, pad_bilateral, sample_kin
from data_generation.oracles.plan_c.interception import rebuild_settled_root
from envs.observations.airborne_obs import observe_airborne
from envs.observations.observable_obs import ObservableObsState
from envs.outcomes.ground_drop import arm, latched
from envs.simulation.ground_sim import make_ground_sim
from envs.step_legal import step_legal

VERSION = "controlled_release_v1"
WINDOW = 8
HOLD_SECONDS = 12.0


def contacts(sim):
    result = dict(robot_contacts=0, ground_contacts=0, ball_contacts=0)
    for c in sim.data.contact:
        a, b = (int(sim.model.geom_bodyid[g]) for g in (c.geom1, c.geom2))
        if sim.ids.object_body not in (a, b):
            continue
        other = b if a == sim.ids.object_body else a
        key = "ball_contacts" if other == sim.ball_body else "ground_contacts" if other == 0 else "robot_contacts"
        result[key] += 1
    return result


def accepted(report):
    return bool(
        report["initial_bilateral"] and report["recovery_started"]
        and report["contacts_at_recovery"] == 0
        and report["free_before_recovery_s"] >= .02 - 1e-9
        and not report["ground_drop"] and report["ground_samples"] == 0
        and report["continuous_bilateral_s"] >= HOLD_SECONDS - 1e-9
        and report["final_bilateral"] and report["finite"]
    )


def windowed(history, window=WINDOW):
    """Left repeat the initial observation, identically during learning/inference."""
    selected = history[-window:]
    return np.asarray([selected[0]] * (window - len(selected)) + selected, np.float32)


def teacher_action(sim):
    k = sample_kin(sim)
    err = k["p_obj"] - (k["p_hand"] + k["R_hand"] @ np.array([0., 0., .103]))
    velocity = np.zeros(3) if pad_bilateral(sim)["bilateral"] else k["v_obj"] + 100.*err
    return _action_from(sim, velocity, np.zeros(3), TAU_SECURE)


def episode(config, controller="expert", *, policy=None, output=None, render=False, collect_labels=False,
            input_adapter=None):
    sim, _ = make_ground_sim()
    pre = rebuild_settled_root(sim, config)
    dt = float(sim.model.opt.timestep)
    start = float(sim.data.time)
    stage = "INITIAL GRASP"
    free_steps = bilateral_steps = max_bilateral = ground_samples = 0
    finite = True
    rows, frames, history, xs, ys = [], [], [], [], []
    renderer = camera = None
    if render:
        from visualization.camera import mjv_camera_from_preset
        renderer = mujoco.Renderer(sim.model, height=480, width=640)
        camera = mjv_camera_from_preset(dict(lookat=[.48, 0, .42], distance=1.12, azimuth=115, elevation=-15))
    original_step = mujoco.mj_step

    def observe(model, data, *args, **kwargs):
        nonlocal free_steps, bilateral_steps, max_bilateral, ground_samples, finite
        original_step(model, data, *args, **kwargs)
        if data is not sim.data:
            return
        c = contacts(sim)
        pb = pad_bilateral(sim)
        free_steps = free_steps + 1 if c["robot_contacts"] == 0 and c["ground_contacts"] == 0 else 0
        bilateral_steps = bilateral_steps + 1 if pb["bilateral"] and stage in ("RECATCH", "FIXED HOLD") else 0
        max_bilateral = max(max_bilateral, bilateral_steps)
        ground_samples += int(c["ground_contacts"] > 0)
        finite = finite and bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        rows.append(dict(t=float(data.time)-start, stage=stage, **c,
                         bilateral=int(pb["bilateral"]), object_z=float(data.xpos[sim.ids.object_body][2])))
        if renderer is not None and (len(rows)-1) % 10 == 0:
            from PIL import Image, ImageDraw
            renderer.update_scene(data, camera=camera)
            picture = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, 640, 44), fill=(15, 20, 25))
            label = "DETACHED" if c["robot_contacts"] == 0 else "GRIPPED" if pb["bilateral"] else "CONTACT"
            draw.text((10, 5), f"{rows[-1]['t']:.3f}s | {stage} | {label}", fill="white")
            draw.text((10, 24), f"{controller} | controlled release | continuous physics", fill="white")
            frames.append(np.asarray(picture))

    report = dict(version=VERSION, criterion="CONTROLLED_RELEASE_12S", SUCCESS_NEW=None,
                  nominal_handoff_evaluated=False, config=config, controller=controller,
                  initial_bilateral=bool(pre["bilateral"]), recovery_started=False,
                  contacts_at_recovery=None, free_before_recovery_s=0., recovery_start_s=None)
    hist = ObservableObsState(.02)
    previous = hold_action(-1)
    try:
        if pre["bilateral"]:
            arm(sim)
            with patch("mujoco.mj_step", observe):
                # Visible initial grip precedes opening. No state restore after here.
                for _ in range(10):
                    if input_adapter is not None:
                        input_adapter.capture(sim, hold_action(1))
                    step_legal(sim, hold_action(1))
                stage = "RELEASE"
                for release_index in range(int(config.get("release_steps", 3))):
                    if input_adapter is not None:
                        input_adapter.capture(sim, hold_action(1 if release_index == 0 else -1))
                    step_legal(sim, hold_action(-1))
                report.update(contacts_at_recovery=contacts(sim)["robot_contacts"],
                              free_before_recovery_s=free_steps*dt,
                              recovery_start_s=float(sim.data.time)-start)
                gate = free_steps*dt >= .02-1e-9 and not latched(sim) and ground_samples == 0
                if gate:
                    report["recovery_started"] = True
                    stage = "RECATCH"
                    for _ in range(750):
                        if stage == "RECATCH":
                            if input_adapter is None:
                                obs = observe_airborne(sim.model, sim.data, sim.ids, sim.fsm, hist)
                                history.append(np.concatenate([obs, previous]))
                                features = windowed(history)
                                xs.append(features)
                            else:
                                input_adapter.capture(sim, previous)
                                features = input_adapter.features()
                                xs.append(features["proprio"])
                            if controller == "expert" or collect_labels:
                                teacher = teacher_action(sim)
                                ys.append(teacher[:3].copy())
                            if controller == "expert":
                                action = teacher
                            elif controller == "close_only":
                                action = hold_action(1)
                            elif controller == "learned":
                                if policy is None:
                                    raise ValueError("learned controller requires a policy")
                                action = hold_action(1)
                                action[:3] = np.clip(policy(features), -1, 1)
                            else:
                                raise ValueError(f"unknown controller: {controller}")
                            if not np.isfinite(action).all():
                                raise ValueError("nonfinite policy command")
                            previous = np.asarray(action, np.float32).copy()
                        else:
                            action = hold_action(1)
                        step_legal(sim, action)
                        if bilateral_steps*dt >= .1-1e-9:
                            stage = "FIXED HOLD"
                        if latched(sim) or ground_samples or not finite or bilateral_steps*dt >= HOLD_SECONDS-1e-9:
                            break
    finally:
        if renderer is not None:
            renderer.close()
        if input_adapter is not None:
            input_adapter.close()
    report.update(ground_drop=bool(latched(sim)), ground_samples=ground_samples,
                  continuous_bilateral_s=bilateral_steps*dt, max_bilateral_s=max_bilateral*dt,
                  final_bilateral=bool(pad_bilateral(sim)["bilateral"]), finite=finite,
                  physics_steps=len(rows), policy_steps=len(xs), final_object_z=float(sample_kin(sim)["obj_z"]))
    report["success"] = accepted(report)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if rows:
            with (output/"contacts.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if render and frames:
            import imageio.v2 as imageio
            for name, selected, fps in (("replay.mp4", frames, 50), ("recatch_slow_5x.mp4", frames[:100], 10)):
                imageio.mimwrite(output/name, selected, fps=fps)
                with imageio.get_reader(str(output/name)) as reader:
                    assert reader.count_frames() == len(selected)
                    assert reader.get_data(len(selected)-1).shape == (480, 640, 3)
            imageio.imwrite(output/"final.png", frames[-1])
    width = 46 if input_adapter is None else input_adapter.numeric_dim
    return report, np.asarray(xs, np.float32).reshape(-1, WINDOW, width), np.asarray(ys, np.float32).reshape(-1, 3)


def curriculum(seed, count):
    rng = np.random.default_rng(seed)
    return [dict(z=float(rng.uniform(.63, .67)), axial_offset=float(rng.uniform(-.001, .001)),
                 tilt_deg=0., release_steps=3, scene_id=f"{seed}-{i:04d}") for i in range(count)]
