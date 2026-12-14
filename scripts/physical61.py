"""Record synchronized physical labels by replaying a successful, mass-checked example."""
from collections import deque
import copy
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from collect_heavy61 import starting_state
from moving_dataset import carry, fork, hold_action, Monitor, st
from post_loss import recovery_opening
from unittest.mock import patch
from state56 import camera
from training.cylinder_fusion import project_point
from training.full_arm_camera import FULL_ARM_CAMERA
from training.whole_frame import WholeHistory256


def quantities(s,scene,launched):
    model=s.model;d=copy.copy(s.data)
    mujoco.mj_fwdPosition(model,d)
    hand=s.ids.hand_body;obj=s.ids.object_body;ball=s.ball_body
    grip=d.xpos[hand]+.103*d.xmat[hand].reshape(3,3)[:,2]
    def linear_velocity(body,point):
        jac=np.empty((3,model.nv))
        mujoco.mj_jac(model,d,jac,None,point,body)
        return jac@d.qvel
    vg=linear_velocity(hand,grip)
    po=d.xpos[obj];vo=linear_velocity(obj,po)
    pr=d.xpos[ball];vr=linear_velocity(ball,pr)
    red_uv=project_point(scene,pr)
    red_in_view=bool(launched and np.isfinite(red_uv).all() and np.all((red_uv>=0)&(red_uv<512)))
    return np.r_[grip,vg,po,vo,pr,vr,d.xmat[obj].reshape(3,3)[:,2]], red_in_view


def label(job, full_root=None, scene_root=None):
    root,stem=job
    _,group,case,iteration=stem.split("_")
    out=(full_root or root)/"labels"/(stem+".npz")
    if out.is_file():return
    ready=starting_state((scene_root or root)/"train"/group)
    sim=fork(ready[0])
    scene=camera(sim, FULL_ARM_CAMERA) if full_root or scene_root else camera(sim)
    with np.load(root/"data"/(stem+".npz")) as data:
        if scene_root and json.loads(str(data["camera_preset"]))!=FULL_ARM_CAMERA:
            raise ValueError(f"Incorrect camera for {stem}")
        spec=json.loads(str(data["spec"]));assert data["ball_mass_kg"]==spec["ball_mass_kg"]==.08
        shift=int(data["carry_ticks"]);states=data["proprio"];y=data["y"];times=data["times"]
    q=deque(maxlen=7);clock=deque(maxlen=7);red=deque(maxlen=7)
    sensor = WholeHistory256(camera=FULL_ARM_CAMERA) if full_root else None
    frames = []
    def sample():
        v,m=quantities(sim,scene,launched);q.append(v);red.append(m);clock.append(float(sim.data.time))
        if sensor is not None and len(frames)<len(times) and abs(sim.data.time-times[len(frames)])<1e-8:
            sensor.capture(sim,hold_action(1))
            frames.append(sensor.frames[-1])
    launched=False
    for a in ready[1]:
        sample();st.step_legal(sim,a)
    for j in range(shift):
        sample();st.step_legal(sim,carry(sim,ready[3](j)))
    st.launch_ball(sim,**spec)
    assert abs(sim.model.body_mass[sim.ball_body]-.08)<1e-12
    launched=True
    m=Monitor(sim)
    with patch.object(mujoco,"mj_step",m):
        for j in range(25):
            sample();st.step_legal(sim,carry(sim,ready[3](j+shift)))
            if m.free>=10 or m.ground or m.invalid:break
    assert m.free>=10 and m.hit and not m.ground and not m.invalid
    values=list(q);masks=list(red);timestamps=list(clock)
    with recovery_opening(10):
        for j,row in enumerate(y):
            np.testing.assert_allclose(sim.data.qpos[sim.model.jnt_qposadr[sim.ids.arm_jnt]],states[j,-1,34:41],atol=1e-6)
            sample();values.append(q[-1]);masks.append(red[-1]);timestamps.append(clock[-1])
            a=hold_action(1);a[[0,1,2,6]]=row;st.step_legal(sim,a)
    np.testing.assert_allclose(timestamps,times,atol=1e-8,rtol=0)
    if sensor is not None:
        sensor.close()
        assert len(frames) == len(times)
        image_file = full_root / "data" / (stem + ".npz")
        image_tmp = image_file.with_suffix(".partial.npz")
        with np.load(root/"data"/(stem+".npz")) as source:
            fields = {key:source[key] for key in source.files if key!="frames"}
        np.savez_compressed(image_tmp, **fields, frames=frames, camera_preset=json.dumps(FULL_ARM_CAMERA))
        image_tmp.replace(image_file)
    temp=out.with_suffix(".partial.npz")
    np.savez_compressed(temp,name=stem,physical=np.asarray(values,np.float32),red_in_view=masks,times=times)
    temp.replace(out)


def label_group(job):
    root,names,full_root,scene_root=job
    for name in names:label((root,name),full_root,scene_root)
    return len(names)


if __name__=="__main__":
    root=Path(sys.argv[1]);total=int(sys.argv[2])
    direct=len(sys.argv)>3 and sys.argv[3]=="--direct-full"
    scene_root=Path(sys.argv[4]) if direct else None
    full_root=Path(sys.argv[3]) if len(sys.argv)>3 and not direct else None
    destination=full_root or root
    if full_root:
        if full_root.resolve()==root.resolve():raise ValueError("Use a separate full-arm dataset directory")
        (full_root/"data").mkdir(exist_ok=True,parents=True)
        (full_root/"camera.json").write_text(json.dumps(FULL_ARM_CAMERA))
    (destination/"labels").mkdir(exist_ok=True)
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        while True:
            complete={p.stem for p in (destination/"labels").glob("heavy*.npz") if ".partial" not in p.name}
            if len(complete)>=total:break
            pending=sorted(p.stem for p in (root/"data").glob("heavy*.npz") if ".partial" not in p.name and p.stem not in complete)
            if pending:
                groups={}
                for name in pending:groups.setdefault(name.split("_")[1],[]).append(name)
                for _ in pool.imap_unordered(label_group,[(root,n,full_root,scene_root) for names in groups.values() for n in [names[i:i+16] for i in range(0,len(names),16)]]):pass
            else:time.sleep(5)
