"""Export perception-only clips at first recovery from unsuccessful training searches."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from train_moving import rebuild, fork, hold_action, st
from moving_dataset import mp
from physical61 import quantities
from state56 import camera
from training.cylinder_fusion import project_point
from training.full_arm_camera import FULL_ARM_CAMERA
from training.whole_frame import WholeHistory256


def replay(job):
    folder,out=job
    result=json.loads((folder/"natural_outcome.json").read_text())
    assert result["status"]=="expert_failed" and folder.parent.name=="train"
    dest=out/(folder.name+".npz")
    if dest.exists():return
    case=json.loads((folder/"cases.json").read_text())[0]
    initial,warm=rebuild(folder);sim=fork(initial);prev=hold_action(1)
    sensor=WholeHistory256(camera=FULL_ARM_CAMERA)
    scene=camera(sim,FULL_ARM_CAMERA);uv=deque(maxlen=8)
    def capture():
        sensor.capture(sim,prev)
        pos=quantities(sim,scene,True)[0][6:9]
        uv.append(project_point(scene,pos,256,256))
    with np.load(folder/"0.npz") as z:pre,q=z["pre"],z["q"]
    try:
        for actions in (warm,pre):
            if actions is pre:st.launch_ball(sim,**case["spec"])
            for action in actions:
                capture()
                st.step_legal(sim,action);prev=action
        np.testing.assert_allclose(sim.data.qpos,q,rtol=0,atol=1e-8)
        capture()
        assert len(uv)==8 and np.allclose(np.diff(sensor.times),.02)
        tmp=dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp,frames=np.stack(sensor.frames),uv=np.asarray(uv,np.float32))
        tmp.replace(dest)
    finally:sensor.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--manifest", type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.manifest:
        groups=json.loads(args.manifest.read_text())["groups"]
        if len(groups)!=len(set(groups)) or not all(isinstance(g,int) for g in groups):
            raise ValueError("Expected distinct numeric training group IDs")
        paths=[args.root/"train"/str(group) for group in groups]
    else:
        paths=[p.parent for p in sorted((args.root/"train").glob("*/natural_outcome.json"))
               if json.loads(p.read_text())["status"]=="expert_failed"]
        rng=np.random.default_rng(631);rng.shuffle(paths)
        paths=paths[:64]
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        pool.map(replay,[(p,args.out) for p in paths])
    print("Perception-only train clips:",len(list(args.out.glob("*.npz"))))
