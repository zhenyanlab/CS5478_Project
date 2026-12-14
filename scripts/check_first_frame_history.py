"""Paired image-history controls at the first recovery decision of frozen test scenes."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from moving_dataset import fork, hold_action, st
from physical61 import quantities
from relational61 import Sensor, geometry_target, load_model
from state56 import camera
from train_moving import rebuild


@torch.inference_mode()
def check(job):
    root, checkpoint, count, row = job
    group, case = row["group"], row["id"]
    folder=root/"test"/str(group)
    spec=json.loads((folder/"cases.json").read_text())[case]["spec"]
    model=load_model(checkpoint,256)
    initial,warm=rebuild(folder)
    sim=fork(initial)
    sensor=Sensor(camera=model.camera_preset)
    prev=hold_action(1)
    with np.load(folder/f"{case}.npz") as z:
        pre,q=z["pre"],z["q"]
    try:
        for actions in (warm,pre):
            if actions is pre:
                st.launch_ball(sim,**spec)
            for action in actions:
                sensor.capture(sim,prev)
                st.step_legal(sim,action)
                prev=action
        np.testing.assert_allclose(sim.data.qpos,q,rtol=0,atol=1e-8)
        sensor.capture(sim,prev)
        f=sensor.features(record=False)
    finally:
        sensor.close()
    rgb=torch.from_numpy(f["images"])[None]
    robot=torch.from_numpy(f["proprio"])[None]
    physical=quantities(sim,camera(sim,model.camera_preset),True)[0]
    truth=geometry_target(torch.tensor(physical[None],dtype=torch.float32))[0,:6]
    result={}
    for mode,pixels in (("normal",rgb),("repeat_last",rgb[:,-1:].expand_as(rgb)),("black",torch.zeros_like(rgb))):
        plan,geometry=model(pixels,robot)
        diff=geometry[0,:6]-truth
        result[mode]={"position_mm":float(100*diff[:3].norm()),"velocity_mps":float(diff[3:].norm())}
    baseline=next(r for r in json.loads((checkpoint/f"eval{count}"/f"w256_{group}.json").read_text()) if r["id"]==case)
    np.testing.assert_allclose(result["normal"]["position_mm"],baseline["position_error_mm"],rtol=1e-5,atol=.002)
    np.testing.assert_allclose(result["normal"]["velocity_mps"],baseline["velocity_error_mps"],rtol=1e-5,atol=.0001)
    return dict(group=group,id=case,metrics=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("root","checkpoint","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--count",type=int,default=64)
    args=parser.parse_args()
    rows=json.loads((args.root/"primary2000.json").read_text())[:args.count]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        records=pool.map(check,[(args.root,args.checkpoint,args.count,row) for row in rows])
    metrics={mode:{key:float(np.median([r["metrics"][mode][key] for r in records])) for key in ("position_mm","velocity_mps")} for mode in ("normal","repeat_last","black")}
    args.output.write_text(json.dumps(dict(n=len(records),first_decision_medians=metrics,records=records),indent=2))
    print(metrics)
