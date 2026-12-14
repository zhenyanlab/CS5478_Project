"""Measure first-command direction bias on the audited training demonstrations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import hold_action, mp, prefix, st, write
from controllers.recovery.action_map import AIRBORNE_V3, map_action
from relational61 import load_model, sequence
from test_cylinder_state_policy import horizontal_angle


@torch.inference_mode()
def measure(job):
    scenes,dataset,run,r=job
    name=r["name"]
    frames,ix,h,targets,_,_,_=sequence(dataset,name)
    model=load_model(run/"candidate",256)
    plan,_=model(torch.from_numpy(frames[ix[0]])[None],torch.from_numpy(h[:1]))
    with np.load(dataset/"data"/(name+".npz")) as data:
        tick=int(data["trigger_tick"])
    _,snaps,_,_,_,_,_=prefix(scenes/"train"/str(r["group"]))
    s=snaps[tick][0]
    def world(u):
        a=hold_action(1)
        a[:3]=np.clip(u[:3],-1,1)
        return map_action(a,s.fsm.r_des,s.data.xmat[s.ids.hand_body].reshape(3,3),AIRBORNE_V3)["v_world"]
    expert=world(targets[0,0])
    network=world(plan[0,0].numpy())
    return dict(group=r["group"],expert=expert.tolist(),network=network.tolist(),
                angle=horizontal_angle(expert,network))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("scenes","dataset","run","out"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    records=json.loads((args.dataset/"acceptance.json").read_text())["records"]
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(measure,[(args.scenes,args.dataset,args.run,r) for r in records])
    summary={k:sum(r[k][0]>0 and r[k][1]>0 for r in rows) for k in ("expert","network")}
    summary["opposed"]=sum(r["angle"] is not None and r["angle"]>90 for r in rows)
    write(args.out,dict(cases=len(rows),both_xy_positive=summary,records=rows))
    print(summary)
