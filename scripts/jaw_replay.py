"""Measure cylinder entry into the gaps between all opposing finger-pad boxes."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from impact_intercept import restore
from moving_dataset import fork, hold_action, mp, rescue, st
from natural_impacts import write
from post_loss import recovery_opening


@lru_cache(None)
def probe():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body><freejoint/><geom type="box" size=".1 .1 .1"/></body>
      <body><freejoint/><geom type="cylinder" size=".018 .03"/></body>
      </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def clearance(half_size, center, rotation, cylinder_size):
    # Place a virtual gap and cylinder in a separate collision query. The
    # simulation model, controls and contacts are never modified by measurement.
    m, d = probe()
    # Inset the sampled gap by 10 microns so mere contact with its boundary
    # is excluded even when GJK reports zero depth for symmetric overlaps.
    m.geom_size[0] = np.maximum(np.asarray(half_size)-1.e-5, 1.e-9)
    m.geom_size[1, :2] = cylinder_size
    d.geom_xpos[0] = 0
    d.geom_xmat[0] = np.eye(3).ravel()
    d.geom_xpos[1] = center
    d.geom_xmat[1] = rotation.ravel()
    return float(mujoco.mj_geomDistance(m, d, 0, 1, 1., None))


class Jaw:
    def __init__(self, sim):
        self.sim = sim
        self.data = mujoco.MjData(sim.model)
        def pads(body):
            m = sim.model
            boxes = np.flatnonzero((m.geom_bodyid == body) & (m.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (m.geom_contype != 0))
            return boxes[np.argsort(-np.prod(m.geom_size[boxes], axis=1))]
        left, right = pads(sim.ids.left_body), pads(sim.ids.right_body)
        d = self.data
        d.qpos[:] = sim.data.qpos
        mujoco.mj_kinematics(sim.model,d)
        basis = d.geom_xmat[left[0]].reshape(3,3)[:,[0,2]]
        separation = (d.geom_xpos[left,None]-d.geom_xpos[right][None]) @ basis
        match = np.linalg.norm(separation,axis=2).argmin(1)
        assert len(set(match)) == len(left) == len(right)
        self.pairs = list(zip(left,right[match]))

    def measure(self):
        sim, d = self.sim, self.data
        m = sim.model
        d.qpos[:] = sim.data.qpos
        mujoco.mj_kinematics(m, d)
        obj = sim.ids.object_geom
        distances = []
        for i,(lpad,rpad) in enumerate(self.pairs):
            rot = d.geom_xmat[lpad].reshape(3,3)
            left, right = d.geom_xpos[[lpad,rpad]]
            half = m.geom_size[lpad].copy()
            half[1] = abs((left-right) @ rot[:,1])/2 - half[1]
            delta = rot.T @ (d.geom_xpos[obj] - .5*(left+right))
            if i == 0:
                gap = max(0., 2*half[1])
                center = float(np.linalg.norm(delta))
            if half[1] > 1.e-5:
                distances.append(clearance(half,delta,rot.T @ d.geom_xmat[obj].reshape(3,3),m.geom_size[obj,:2]))
        dist = min(distances,default=None)
        return dict(gap_mm=1000*gap, center_mm=1000*center,
                    entry=dist is not None and dist <= 1.e-8,
                    clearance_mm=None if dist is None else 1000*dist)


def legacy(sim, x, j):
    close, turn, brake, stop = np.rint(x[:4]).astype(int)
    v = x[4:7] if j < turn else x[7:10] if j < brake else x[10:13] if j < stop else np.zeros(3)
    return st._action_from(sim, v, np.zeros(3), st.TAU_OPEN if j < close else st.TAU_SECURE)


def replay(sim, policy):
    branch = fork(sim)
    jaw = Jaw(branch)
    start = float(branch.data.time)
    samples = [dict(ms=0., **jaw.measure(), bilateral=False)]
    original = mujoco.mj_step
    clock = dict(close_command_ms=None, ground_ms=None)

    def tick(*a, **kw):
        original(*a, **kw)
        time = round(1000*(branch.data.time-start), 3)
        if st.contacts(branch)["ground_contacts"] and clock["ground_ms"] is None:
            clock["ground_ms"] = time
        if clock["ground_ms"] is None and time <= 1200:
            samples.append(dict(ms=time, **jaw.measure(), bilateral=bool(st.pad_bilateral(branch)["bilateral"])))

    def action(s, j):
        cmd = policy(s, j)
        if cmd[6] > 0 and clock["close_command_ms"] is None:
            clock["close_command_ms"] = 20*j
        return cmd

    with recovery_opening(10), patch.object(mujoco, "mj_step", tick):
        ok, actions, monitor = rescue(branch, action)
    entry = next((r for r in samples if r["entry"]), None)
    closest = min(samples, key=lambda r:r["center_mm"])
    close = next((r for prev,r in zip(samples,samples[1:]) if clock["close_command_ms"] is not None
                  and r["ms"] > clock["close_command_ms"] and r["gap_mm"] < prev["gap_mm"]-.01),None)
    observed = dict(**clock, initial=samples[0], first_entry=entry, closest=closest, first_closing=close,
                    bilateral=any(r["bilateral"] for r in samples), caught=bool(ok))
    return observed, np.asarray(actions), np.asarray(monitor.rows)


def diagnose(job):
    root, source, group = job
    folder = root/"train"/str(group)
    case = json.loads((folder/"cases.json").read_text())[0]
    assert case["spec"]["ball_mass_kg"] == .08
    sim = restore(folder, case)
    result = json.loads((source/f"{group}_0.json").read_text())
    assert result["success"] is False
    row, _, _ = replay(sim, lambda s,j:legacy(s, result["x"], j))
    return dict(group=group, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root","source","out"):
        parser.add_argument(key,type=Path)
    a = parser.parse_args()
    groups = json.loads((a.source/"manifest.json").read_text())["groups"]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        rows = pool.map(diagnose, [(a.root,a.source,g) for g in groups])
    a.out.mkdir(parents=True,exist_ok=True)
    stats = dict(n=len(rows),entry=sum(r["first_entry"] is not None for r in rows),
                 initially_inside=sum(r["initial"]["entry"] for r in rows),
                 bilateral=sum(r["bilateral"] for r in rows),caught=sum(r["caught"] for r in rows))
    write(a.out/"jaw32.json",dict(**stats,records=rows))
    print(stats)
