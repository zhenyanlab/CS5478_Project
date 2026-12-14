"""Balanced left/right diagnostic on held-out impacts sharing a launch posture."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from moving_dataset import fork, hold_action, mp, st
from physical61 import quantities
from relational61 import Sensor, load_model
from state56 import camera
from train_moving import rebuild
from training.cylinder_fusion import project_point


def horizontal_speed(scene, position, velocity):
    # Central difference of the perspective projection, expressed in pixels/second.
    dt = 1.e-4
    right = project_point(scene, position + dt * velocity, 256, 256)[0]
    left = project_point(scene, position - dt * velocity, 256, 256)[0]
    return float((right-left)/(2*dt))


def replay(sim, spec, actions, sensor=None, previous=None):
    st.launch_ball(sim, **spec)
    assert np.isclose(sim.model.body_mass[sim.ball_body], .08)
    for action in actions:
        if sensor is not None:
            sensor.capture(sim, previous)
        st.step_legal(sim, action)
        previous = action
    if sensor is not None:
        sensor.capture(sim, previous)


@torch.inference_mode()
def test(root, checkpoint):
    model=load_model(checkpoint,256)
    manifest=json.loads((root/"primary2000.json").read_text())
    selected=[]
    scanned=0
    for group in dict.fromkeys(r["group"] for r in manifest):
        folder=root/"test"/str(group)
        table=json.loads((folder/"cases.json").read_text())
        initial,warm=rebuild(folder)
        launch=fork(initial)
        for action in warm:
            st.step_legal(launch,action)
        sides={-1:[],1:[]}
        for row in (r for r in manifest if r["group"]==group):
            case=row["id"]
            spec=table[case]["spec"]
            with np.load(folder/f"{case}.npz") as z:
                pre,q=z["pre"],z["q"]
            sim=fork(launch)
            replay(sim,spec,pre)
            np.testing.assert_allclose(sim.data.qpos,q,rtol=0,atol=1e-8)
            scene=camera(sim,model.camera_preset)
            ph=quantities(sim,scene,True)[0]
            speed=horizontal_speed(scene,ph[6:9],ph[9:12])
            scanned+=1
            if abs(speed)>=50:
                side=1 if speed>0 else -1
                if len(sides[side])<4:
                    sides[side].append((case,spec,pre,speed))
            if min(map(len,sides.values()))==4:
                break
        n=min(map(len,sides.values()))
        if n<2:
            continue
        for side in (-1,1):
            for case,spec,pre,speed in sides[side][:n]:
                sim=fork(initial)
                sensor=Sensor(camera=model.camera_preset)
                prev=hold_action(1)
                try:
                    for action in warm:
                        sensor.capture(sim,prev)
                        st.step_legal(sim,action)
                        prev=action
                    np.testing.assert_array_equal(sim.data.qpos,launch.data.qpos)
                    np.testing.assert_array_equal(sim.data.qvel,launch.data.qvel)
                    replay(sim,spec,pre,sensor,prev)
                    inputs=sensor.features(record=False)
                finally:
                    sensor.close()
                robot=torch.from_numpy(inputs["proprio"])[None]
                rgb=torch.from_numpy(inputs["images"])[None]
                grip=inputs["proprio"][-1,-6:]
                scene=camera(sim,model.camera_preset)
                output={}
                for mode,imgs in (("normal",rgb),("repeat_last",rgb[:,-1:].expand_as(rgb))):
                    _,geo=model(imgs,robot)
                    obj=grip[:3]+.10*geo[0,:3].numpy()
                    vel=grip[3:]+geo[0,3:6].numpy()
                    pred=horizontal_speed(scene,obj.astype(float),vel)
                    output[mode]=dict(predicted_px_s=pred,correct=bool(pred*side>0))
                if hasattr(model,"locate"):
                    _,uv=model.locate(rgb)
                    for lag in (1,2):
                        rate=float((uv[0,-1,0]-uv[0,-1-lag,0])/(.02*lag))
                        output[f"visual_{20*lag}ms"]=dict(predicted_px_s=rate,correct=bool(rate*side>0))
                selected.append(dict(group=group,case=case,actual_px_s=speed,side=side,outputs=output))
        if len({r["group"] for r in selected})>=4:
            break
    if not selected:
        raise ValueError("No matched poses with both directions")
    stats={mode:{key:[sum(r["outputs"][mode]["correct"] for r in selected if r["side"]==side),
                      sum(r["side"]==side for r in selected)] for key,side in (("left",-1),("right",1))}
           for mode in selected[0]["outputs"]}
    return dict(scanned=scanned,n=len(selected),poses=len({r["group"] for r in selected}),
                threshold_px_per_s=50,stats=stats,records=selected)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("root","checkpoint","out"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    st.init(mp.Lock())
    report=test(args.root,args.checkpoint)
    args.out.write_text(json.dumps(report,indent=2))
    print(report["poses"],report["n"],report["stats"])
