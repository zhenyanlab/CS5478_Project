"""Capture RGB and motion labels from training-only moving impacts for visual interception."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_trigger_expert import fork, mp, prefix, save_npz, st, write
from diagnose_truth_pursuit import contact_row,track
from impact_retry import hold_action
from natural_impacts import FULL_ARM_CAMERA
from physical61 import camera,quantities
from relational61 import Sensor
from train_binary_grasp import first_event
from training.cylinder_fusion import project_point


def capture(job):
    folder,out,g=job
    dest=out/"train"/f"{g}.npz"
    if dest.is_file():
        return g
    ends,snaps,*_=prefix(folder,history=True)
    tick=ends[0]
    initial,prev,_=snaps[tick]
    s=fork(initial)
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    view=camera(s,FULL_ARM_CAMERA)
    frames,states,uv,labels=[],[],[],[]
    def frame(sim,previous,launched):
        b=fork(sim)
        mujoco.mj_forward(b.model,b.data)
        sensor.capture(b,previous)
        q,_=quantities(b,view,launched)
        pixels=np.stack([project_point(view,q[k:k+3],256,256) for k in (6,12)])
        if not launched:
            pixels[1]=np.nan
        frames.append(sensor.frames[-1].copy())
        states.append(sensor.proprio[-1].copy())
        uv.append(pixels)
        labels.append(np.r_[q[6:9]-q[:3],q[9:12]])
    try:
        for t in range(tick-70,tick,10):
            frame(*snaps[t])
        for j in range(18):
            frame(s,prev,True)
            prev=track(s) if g%3 else hold_action(1)
            rows=[]
            st.step_legal(s,prev,after_substep=lambda b:rows.append(contact_row(b)))
            if first_event(rows) is not None:
                break
    finally:
        sensor.close()
    save_npz(dest,frames=np.stack(frames),robot=states,uv=uv,truth=labels)
    return g


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    out=a.out
    runs=out.parent
    (out/"train").mkdir(exist_ok=True,parents=True)
    manifest=json.loads((runs/"closed_pursuit76"/"train_manifest.json").read_text())
    new=runs/"verified_bc78"/"new_scenes"
    for f in (new/"train").glob("*/0.npz"):
        manifest.append(dict(group=int(f.parent.name),root=str(new)))
    assert len({r["group"] for r in manifest})==len(manifest)
    write(out/"training_manifest.json",manifest)
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        groups=list(pool.imap_unordered(capture,[(Path(r["root"])/"train"/str(r["group"]),out,r["group"]) for r in manifest]))
    print("captured",len(groups),flush=True)
