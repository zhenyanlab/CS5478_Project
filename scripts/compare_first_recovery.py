"""Measure the first command for matched checkpoints on the same restored simulation state."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from impact_intercept import restore
from moving_dataset import fork,mp,st
from post_loss import recovery_opening


def distance_mm(sim):
    # Update kinematics on a copy so measurement cannot change the rollout.
    import copy
    data=copy.copy(sim.data)
    mujoco.mj_fwdPosition(sim.model,data)
    hand=sim.ids.hand_body
    grip=data.xpos[hand]+.103*data.xmat[hand].reshape(3,3)[:,2]
    return float(1000*np.linalg.norm(grip-data.xpos[sim.ids.object_body]))


def measure(job):
    root,experiment,count,row=job
    group=row["group"];case=row["id"]
    folder=root/"test"/str(group)
    sim=restore(folder,json.loads((folder/"cases.json").read_text())[case])
    start=distance_mm(sim)
    result=dict(group=group,id=case,start_mm=start)
    for variant in ("control","motion"):
        trace=experiment/variant/f"eval{count}"/"actions_256"/f"fresh_{group}_{case}.npz"
        with np.load(trace) as z:
            actions=z["actions"]
            assert len(actions)>=2 and z["opening"]==10
        with recovery_opening(10):
            branch=fork(sim);st.step_legal(branch,actions[0])
            after20=distance_mm(branch)
            held=fork(branch);st.step_legal(held,actions[0])
            st.step_legal(branch,actions[1])
            result[variant]=dict(after20_mm=after20,after40_mm=distance_mm(branch),
                                 first_held40_mm=distance_mm(held))
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("test","experiment"):ap.add_argument(key,type=Path)
    ap.add_argument("--count",type=int,default=64)
    args=ap.parse_args()
    rows=json.loads((args.test/"primary2000.json").read_text())[:args.count]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        values=pool.map(measure,[(args.test,args.experiment,args.count,r) for r in rows])
    stats={}
    keys=("after20_mm","after40_mm","first_held40_mm")
    for variant in ("control","motion"):
        path=args.experiment/variant
        stats[variant]=dict(closed_loop=json.loads((path/f"eval{args.count}"/"summary.json").read_text()),
                            direction=json.loads((path/"direction.json").read_text())["stats"],
                            median_mm={k:float(np.median([r[variant][k] for r in values])) for k in keys},
                            median_change_mm={k:float(np.median([r[variant][k]-r["start_mm"] for r in values])) for k in keys})
    report=dict(cases=args.count,summary=stats,records=values,
                motion_closer={k:sum(r["motion"][k]<r["control"][k] for r in values) for k in keys})
    (args.experiment/"comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(stats))
