"""Diagnostic only: replace just the first predicted cylinder velocity and replay the action."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from check_horizontal_direction import Sensor, camera, fork, hold_action, load_model, mp, quantities, rebuild, replay, st
from compare_first_recovery import distance_mm
from post_loss import recovery_opening


def first_action(plan):
    a=hold_action(1)
    u=plan[0,0].cpu().numpy().copy()
    u[3]=1 if u[3]>=0 else -1
    a[[0,1,2,6]]=u.clip(-1,1)
    return a


@torch.inference_mode()
def measure(root,checkpoint,rows):
    model=load_model(checkpoint,256)
    results=[]
    for group,case in [(r["group"],r["case"]) for r in rows]:
        folder=root/"test"/str(group)
        spec=json.loads((folder/"cases.json").read_text())[case]["spec"]
        initial,warm=rebuild(folder);sim=fork(initial)
        with np.load(folder/f"{case}.npz") as z:pre,q=z["pre"],z["q"]
        prev=hold_action(1)
        sensor=Sensor(camera=model.camera_preset)
        try:
            for a in warm:
                sensor.capture(sim,prev);st.step_legal(sim,a);prev=a
            replay(sim,spec,pre,sensor,prev)
            inputs=sensor.features(record=False)
        finally:sensor.close()
        np.testing.assert_allclose(sim.data.qpos,q,rtol=0,atol=1e-8)
        imgs=torch.from_numpy(inputs["images"])[None];robot=torch.from_numpy(inputs["proprio"])[None]
        plan,geom=model(imgs,robot)
        hidden,last=model.encode(imgs,robot)
        # Keep the visual shortcut and every other geometry coordinate unchanged.
        raw,_=model.from_features(hidden,last,geom)
        physical=quantities(sim,camera(sim,model.camera_preset),True)[0]
        corrected=geom.clone()
        corrected[0,3:6]=torch.tensor(physical[9:12]-physical[3:6])
        alternative,_=model.from_features(hidden,last,corrected)
        commands=[first_action(plan),first_action(plan+(alternative-raw))]
        gaps=[]
        with recovery_opening(10):
            for action in commands:
                branch=fork(sim)
                st.step_legal(branch,action);d20=distance_mm(branch)
                st.step_legal(branch,action);gaps.append([d20,distance_mm(branch)])
        results.append(dict(group=group,id=case,normal_mm=gaps[0],true_velocity_mm=gaps[1],
                            command_change=float(np.linalg.norm(commands[0][:3]-commands[1][:3]))))
    change=np.array([np.subtract(r["true_velocity_mm"],r["normal_mm"]) for r in results])
    return dict(n=len(results),median_change_mm=np.median(change,axis=0).tolist(),
                closer=(change<0).sum(axis=0).tolist(),records=results)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path);ap.add_argument("checkpoint",type=Path)
    args=ap.parse_args()
    st.init(mp.Lock())
    rows=json.loads((args.checkpoint/"direction.json").read_text())["records"]
    report=measure(args.root,args.checkpoint,rows)
    (args.checkpoint/"velocity_intervention.json").write_text(json.dumps(report,indent=2))
    print(report["median_change_mm"],report["closer"])
