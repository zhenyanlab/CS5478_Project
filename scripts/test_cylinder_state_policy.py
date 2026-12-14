"""Closed-loop ablation of the cylinder position and velocity supplied to the frozen action head."""
import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from compare_contact_paths import trial
from contact_trigger_expert import FULL_ARM_CAMERA, camera, consecutive_free, fork, hold_action, mp, prefix, st, write
from controllers.recovery.action_map import AIRBORNE_V3, map_action
from models.relational_catch import RelationalCatch, geometry_target
from physical61 import quantities
from relational61 import Sensor, load_model
from train_contact_policy import strict_catch


SLICES = {"network": slice(0, 0), "position": slice(0, 3),
          "velocity": slice(3, 6), "both": slice(0, 6)}


def override(estimated, truth, mode):
    corrected = estimated.clone()
    indices = SLICES[mode]
    corrected[:, indices] = truth[:, indices]
    return corrected


def horizontal_angle(a, b):
    a, b = np.asarray(a)[:2], np.asarray(b)[:2]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1.e-9:
        return None
    return float(np.degrees(np.arccos(np.clip(a @ b / norm, -1., 1.))))


@torch.inference_mode()
def compare(job):
    scenes, run, group, trigger, expert_action, passive = job
    model = load_model(run / "candidate", 256)
    assert type(model) is RelationalCatch
    ends, snapshots, observed, _, _, _, _ = prefix(scenes / "test" / str(group), history=True)
    tick = ends[trigger == "delayed"]
    initial, previous, _ = snapshots[tick]
    scene = camera(initial, FULL_ARM_CAMERA)
    prior = consecutive_free(observed[:tick][::-1])
    conditions = {}
    for mode in SLICES:
        sensor = Sensor(camera=FULL_ARM_CAMERA)
        prev = previous.copy()
        first = {}

        def capture(s, action):
            sample = fork(s)
            mujoco.mj_forward(sample.model, sample.data)
            sensor.capture(sample, action)

        def policy(s, j):
            nonlocal prev
            capture(s, prev)
            x = sensor.features(record=False)
            hidden, numeric = model.encode(torch.from_numpy(x["images"])[None],
                                           torch.from_numpy(x["proprio"])[None])
            geom = model.geometry(hidden)
            physical = quantities(s, scene, True)[0]
            target = geometry_target(torch.tensor(physical[None], dtype=geom.dtype))
            plan, _ = model.from_features(hidden, numeric, override(geom, target, mode))
            if j == 0 and mode == "network":
                direct,_=model(torch.from_numpy(x["images"])[None],torch.from_numpy(x["proprio"])[None])
                torch.testing.assert_close(plan,direct,rtol=0,atol=0)
            u = plan[0, 0].numpy().copy()
            u[3] = 1 if u[3] >= 0 else -1
            prev = hold_action(1)
            prev[[0, 1, 2, 6]] = np.clip(u, -1, 1)
            if j == 0:
                pred = geom[0].numpy()
                position = physical[:3] + .1 * pred[:3]
                velocity = physical[3:6] + pred[3:6]
                cmd = map_action(prev, s.fsm.r_des, s.data.xmat[s.ids.hand_body].reshape(3, 3),
                                 AIRBORNE_V3)["v_world"]
                first.update(position_error_mm=float(1000*np.linalg.norm(position-physical[6:9])),
                             velocity_error_mps=float(np.linalg.norm(velocity-physical[9:12])),
                             estimated_position=position.tolist(), actual_position=physical[6:9].tolist(),
                             estimated_velocity=velocity.tolist(), actual_velocity=physical[9:12].tolist(),
                             velocity_angle_deg=horizontal_angle(velocity, physical[9:12]),
                             command=cmd.tolist(), expert_command=expert_action,
                             command_angle_deg=horizontal_angle(cmd, expert_action))
            return prev
        try:
            for t in range(tick-70, tick, 10):
                s, a, _ = snapshots[t]
                capture(s, a)
            info, actions, post, trajectory = trial(initial, policy, prior, passive, record=True)
        finally:
            sensor.close()
        if mode == "network":
            with np.load(run/"traces"/f"{group}_{trigger}_candidate.npz") as z:
                recorded=z["actions"]
                np.testing.assert_array_equal(actions[:,6],recorded[:,6])
                max_change=float(np.abs(actions-recorded).max())
                np.testing.assert_allclose(actions,recorded,rtol=0,atol=.001)
                assert info["caught"]==strict_catch(z["post"],prior,passive)
                assert info["any_bilateral"]==bool(z["post"][:,3].any())
                first["max_control_replay_delta"]=max_change
        gap80 = next((r["gap_mm"] for r in trajectory if r["ms"] == 80), None)
        conditions[mode] = dict(first=first, gap80_mm=gap80, **info)
    return dict(group=group, trigger=trigger, conditions=conditions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("scenes", "run", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    recorded = json.loads((args.run/"comparison.json").read_text())["records"]
    passive = {r["group"]: r["passive_fell"] for r in recorded}
    with (args.run/"pairs/paths.csv").open() as f:
        experts = [r for r in csv.DictReader(f) if r["policy"] == "expert" and int(r["ms"]) == 0]
    jobs = [(args.scenes, args.run, int(r["group"]), r["mode"],
             [float(r[f"cmd_mps_{a}"]) for a in "xyz"], passive[int(r["group"])]) for r in experts]
    assert len(jobs) == len({(j[2],j[3]) for j in jobs}) == 9
    with mp.Pool(4, st.init, (mp.Lock(),)) as pool:
        rows = pool.map(compare, jobs)
    stats = {}
    for mode in SLICES:
        cond = [r["conditions"][mode] for r in rows]
        angles = [c["first"]["command_angle_deg"] for c in cond]
        assert all(a is not None for a in angles) and all(c["gap80_mm"] is not None for c in cond)
        stats[mode] = dict(caught=sum(c["caught"] for c in cond),
                           bilateral=sum(c["any_bilateral"] for c in cond),
                           opposed=sum(a>90 for a in angles), median_angle_deg=float(np.median(angles)),
                           median_gap80_mm=float(np.median([c["gap80_mm"] for c in cond])))
    first = [r["conditions"]["network"]["first"] for r in rows]
    stats["perception"] = {k:float(np.median([f[k] for f in first]))
                           for k in ("position_error_mm","velocity_error_mps","velocity_angle_deg")}
    write(args.out, dict(cases=len(rows),summary=stats,records=rows))
    print(stats)
