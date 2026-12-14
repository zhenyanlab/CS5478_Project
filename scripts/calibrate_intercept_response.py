"""Calibrate the robot's Cartesian response from training-only joint-dynamics rollouts."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from contact_trigger_expert import fork,mp,prefix,st,write
from controllers.recovery.action_map import AIRBORNE_V3,hand_translation
from paired_random_releases import read
from post_loss import recovery_opening

HORIZONS=np.arange(1,7)*.02


def tool_state(s):
    d=mujoco.MjData(s.model)
    d.qpos[:]=s.data.qpos
    d.qvel[:]=s.data.qvel
    mujoco.mj_fwdPosition(s.model,d)
    body=s.ids.hand_body
    rotation=d.xmat[body].reshape(3,3).copy()
    pos=d.xpos[body]+.103*rotation[:,2]
    jac=np.empty((3,s.model.nv))
    mujoco.mj_jac(s.model,d,jac,None,pos,body)
    return pos,rotation,jac@d.qvel


def calibrate(job):
    folder,g=job
    ends,snaps,*_=prefix(folder)
    initial=snaps[ends[0]][0]
    origin,rot,initial_v=tool_state(initial)
    rng=np.random.default_rng([82014,g])
    inputs=np.vstack([np.zeros(3),np.eye(3),-np.eye(3),rng.uniform(-1,1,(5,3))])
    xs=[];displacements=[];grip=[]
    with recovery_opening(10):
        for command in inputs:
            b=fork(initial)
            u=np.r_[command,[0.,0.,0.,1.]].astype(np.float32)
            xs.append(np.r_[1.,rot.T@initial_v,hand_translation(u,AIRBORNE_V3)])
            path=[]
            for _ in HORIZONS:
                st.step_legal(b,u)
                pos,_,_=tool_state(b)
                path.append((pos-origin)@rot)
            displacements.append(path)
        for open_steps in (1,2,3):
            b=fork(initial)
            adr=b.model.jnt_qposadr[b.ids.finger_jnt]
            aperture=lambda s:float(s.data.qpos[adr].mean())
            nominal=aperture(b)
            u=np.zeros(7);u[6]=-1.
            for _ in range(open_steps):st.step_legal(b,u)
            start=aperture(b)
            u[6]=1.
            trace=[]
            for _ in range(4):
                st.step_legal(b,u,after_substep=lambda s:trace.append(aperture(s)))
            hit=np.flatnonzero(np.array(trace)<=nominal)
            if len(hit) and start>nominal+.001:
                grip.append([start-nominal,.002*(1+hit[0]),nominal])
    return xs,displacements,grip


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);a=p.parse_args()
    rows=read(a.out.parent/"visual_intercept81"/"training_manifest.json")
    selection=np.random.default_rng(82014).choice(len(rows),40,replace=False)
    jobs=[(Path(rows[i]["root"])/"train"/str(rows[i]["group"]),rows[i]["group"]) for i in selection]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        result=pool.map(calibrate,jobs)
    x=np.concatenate([r[0] for r in result]);y=np.concatenate([r[1] for r in result])
    grip=np.concatenate([r[2] for r in result if len(r[2])])
    coef=np.linalg.lstsq(x,y.reshape(len(x),-1),rcond=None)[0].reshape(7,6,3)
    speed=float(np.median(grip[:,0]/grip[:,1]))
    write(a.out/"response.json",dict(groups=[g for _,g in jobs],probes=len(x),coef=coef.tolist(),
        finger_speed=speed,grip_nominal=float(np.median(grip[:,2])),close_ms_median=float(np.median(grip[:,1])*1000)))
