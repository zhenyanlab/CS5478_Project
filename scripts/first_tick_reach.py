"""Compare cylinder and gripper travel for a grid of legal first-tick commands."""
import argparse
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from impact_intercept import restore
from moving_dataset import fork, hold_action, mp, st
from natural_impacts import write
from post_loss import recovery_opening


def positions(sim, scratch):
    scratch.qpos[:] = sim.data.qpos
    mujoco.mj_kinematics(sim.model,scratch)
    hand=sim.ids.hand_body
    return np.stack([scratch.xpos[hand]+.103*scratch.xmat[hand].reshape(3,3)[:,2],
                     scratch.xpos[sim.ids.object_body]])


def measure(job):
    root,group=job
    folder=root/"train"/str(group)
    case=json.loads((folder/"cases.json").read_text())[0]
    initial=restore(folder,case)
    scratch=mujoco.MjData(initial.model)
    start=positions(initial,scratch)
    initial_gap=np.linalg.norm(start[1]-start[0])
    records=[]
    with recovery_opening(10):
        for xyz in itertools.product((-1.,0.,1.),repeat=3):
            for grip in (-1.,1.):
                s=fork(initial)
                a=hold_action(grip)
                a[:3]=xyz
                st.step_legal(s,a)
                end=positions(s,scratch)
                travel=1000*np.linalg.norm(end-start,axis=1)
                gap=np.linalg.norm(end[1]-end[0])
                records.append(dict(command=[*xyz,grip],change_mm=1000*float(gap-initial_gap),
                                    grip_travel_mm=float(travel[0]),cylinder_travel_mm=float(travel[1])))
    return dict(group=group,initial_gap_mm=1000*initial_gap,best=min(records,key=lambda r:r["change_mm"]))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("root","manifest","out"):ap.add_argument(key,type=Path)
    args=ap.parse_args()
    groups=json.loads(args.manifest.read_text())["groups"]
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(measure,[(args.root,g) for g in groups])
    best=[r["best"] for r in rows]
    report=dict(n=len(rows),commands_per_case=54,closer=sum(r["change_mm"]<0 for r in best),
                median={k:float(np.median([r[k] for r in best])) for k in ("change_mm","grip_travel_mm","cylinder_travel_mm")})
    write(args.out,dict(**report,records=rows))
    print(report)
