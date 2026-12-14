"""Locate missed airborne grasps and replay matched motion- and timing-only changes."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from contact_trigger_expert import fork,mp,prefix,st,write
from diagnose_truth_pursuit import run_observed,contact_row
from evaluate_regrasp_attempts import RetryGrip
from jaw_replay import Jaw
from paired_random_releases import read
from post_loss import recovery_opening
from run_visual_intercept import intercept_velocity,load_reader,Sensor,FULL_ARM_CAMERA
from training.visual_release import read_tactile


def true_state(s):
    b=fork(s)
    d=b.data
    m=b.model
    mujoco.mj_forward(m,d)
    h=b.ids.hand_body
    o=b.ids.object_body
    hand=d.xpos[h]+.103*d.xmat[h].reshape(3,3)[:,2]
    def velocity(p,i):
        jac=np.empty((3,m.nv))
        mujoco.mj_jac(m,d,jac,None,p,i)
        return jac@d.qvel
    return d.xpos[o]-hand, velocity(d.xpos[o],o), velocity(hand,h)


def geometry(initial,actions,post):
    sim=fork(initial)
    jaw=Jaw(sim)
    rows=[]
    records=[]
    def record(b):
        if len(rows)>=len(post):return
        rows.append(contact_row(b))
        records.append(jaw.measure())
    with recovery_opening(10):
        for a in actions:st.step_legal(sim,a,after_substep=record)
    np.testing.assert_array_equal(rows,post)
    phases=actions[:,6]
    reopen=np.flatnonzero(phases<0)
    if not len(reopen):
        return dict(reopened=False)
    start=int(reopen[0]*10)
    # Last ground-contact sample has no remaining airborne opportunity.
    samples=[(i,r) for i,r in enumerate(records) if i>=start and not post[i,1]]
    close=[(i,r) for i,r in samples if phases[i//10]>0]
    entry=[i for i,r in samples if r["entry"]]
    close_entry=[i for i,r in close if r["entry"]]
    closing_starts=np.flatnonzero((phases[:-1]<0)&(phases[1:]>0))+1
    centers=[records[10*j-1]["center_mm"]/10 for j in closing_starts]
    return dict(reopened=True,entered=bool(entry),entered_closing=bool(close_entry),
                entry_ms=2*len(entry),entry_closing_ms=2*len(close_entry),
                retry_count=len(centers),retry_start_centers_cm=centers)


@torch.inference_mode()
def branch(out,initial,tick,snaps,exact,extra_tick):
    previous=snaps[tick][1]
    sensor=None if exact else Sensor(camera=FULL_ARM_CAMERA)
    rule=RetryGrip()
    rule.since=int(extra_tick)
    def capture(b,a):
        sample=fork(b)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,a)
    try:
        if sensor is not None:
            for t in range(tick-70,tick,10):
                s,a,_=snaps[t]
                capture(s,a)
        def policy(s,j):
            nonlocal previous
            if exact:
                rel,vel,hand_v=true_state(s)
                sample=fork(s)
                mujoco.mj_forward(sample.model,sample.data)
                _,ct=read_tactile(sample.model,sample.data,sample.ids)
                touch=ct["contact_present_L"] or ct["contact_present_R"]
            else:
                capture(s,previous)
                x=sensor.features(record=False)
                robot=torch.from_numpy(x["proprio"])[None]
                m=load_reader(out)
                features=m.marks(torch.from_numpy(x["images"]))
                p=m.predict(m.vector(features[None],robot,torch.tensor([j])))[0].numpy()
                rel,vel,hand_v=p[:3],p[3:],robot[0,-1,-3:].numpy()
                touch=bool(robot[0,-1,2:4].any())
            previous=st._action_from(s,intercept_velocity(rel,vel,hand_v),np.zeros(3),st.TAU_SECURE)
            previous[6]=rule.update(j,touch)
            return previous
        with recovery_opening(10):
            ok,actions,post=run_observed(fork(initial),policy)
            checked,_,verified=run_observed(fork(initial),lambda s,j:actions[j])
        assert checked==ok
        np.testing.assert_array_equal(post,verified)
        return bool(ok)
    finally:
        if sensor is not None:sensor.close()


def audit(job):
    out,bench,r=job
    g=r["group"]
    ends,snaps,*_=prefix(bench/"fresh"/"test"/str(g),history=True)
    tick=ends[0]
    s=snaps[tick][0]
    with np.load(out/"checks"/f"{g}.npz") as z:
        geo=geometry(s,z["actions"],z["post"])
        pred=z["predictions"][0]
    _,v,_=true_state(s)
    vp=pred[3:]
    speed=np.linalg.norm(v[:2])
    pn=np.linalg.norm(vp[:2])
    angle=float(np.degrees(np.arccos(np.clip(v[:2]@vp[:2]/(speed*pn),-1,1)))) if speed>.2 and pn>1e-6 else None
    row=dict(group=g,baseline=r["caught"],geo=geo,first_xy_angle=angle,
             first_xy_error=float(np.linalg.norm(vp[:2]-v[:2])),true_xy_speed=float(speed),
             motion100=r["after"],exact=branch(out,s,tick,snaps,True,False),
             hold_extra_20ms=branch(out,s,tick,snaps,False,True))
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("bench",type=Path)
    a=p.parse_args()
    cases=read(a.out/"test_rows.json")
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(audit,[(a.out,a.bench,r) for r in cases])
    miss=[r for r in rows if not r["baseline"]]
    assert len(rows)==200 and len(miss)==124 and all(r["geo"]["reopened"] for r in miss)
    write(a.out/"miss_diagnosis.json",rows)
    print("verified",len(rows),"episodes",flush=True)
