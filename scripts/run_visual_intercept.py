"""Use observed cylinder motion to pursue an airborne intercept with joint dynamics."""
import argparse
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch

from contact_trigger_expert import fork,mp,prefix,save_npz,st,write
from diagnose_truth_pursuit import run_observed,contact_row
from evaluate_regrasp_attempts import RetryGrip,openings,physical_replay
from learn_intercept_vision import MotionReader
from natural_impacts import FULL_ARM_CAMERA
from paired_random_releases import read
from post_loss import recovery_opening
from relational61 import Sensor
from render_binary_grasp import render_verified


def intercept_velocity(relative,velocity,hand_velocity,horizon=.04):
    gravity=np.array([0.,0.,-9.81])
    error=relative+horizon*(velocity-hand_velocity)+.5*horizon**2*gravity
    return velocity+horizon*gravity+18.*error


@lru_cache(1)
def load_reader(out):
    torch.set_num_threads(1)
    model=MotionReader()
    model.load_state_dict(torch.load(out/"motion.pt",map_location="cpu",weights_only=True))
    return model.eval()


def audit_progress(initial,actions,post):
    sim=fork(initial)
    data=mujoco.MjData(sim.model)
    def points(s):
        data.qpos[:]=s.data.qpos
        mujoco.mj_kinematics(s.model,data)
        h=s.ids.hand_body
        hand=data.xpos[h]+.103*data.xmat[h].reshape(3,3)[:,2]
        return np.stack([hand,data.xpos[s.ids.object_body]])
    origin=points(sim)
    n=min(50,len(post))
    verified=[]
    finish=None
    def observe(s):
        nonlocal finish
        if len(verified)<n:
            verified.append(contact_row(s))
            if len(verified)==n:finish=points(s)
    with recovery_opening(10):
        for command in actions[:(n+9)//10]:
            st.step_legal(sim,command,after_substep=observe)
    np.testing.assert_array_equal(verified,post[:n])
    hand,obj=(finish-origin)*100.
    scale=np.linalg.norm(obj[:2])
    return dict(ms=2*n,hand_cm=hand.tolist(),object_cm=obj.tolist(),
                projected_cm=float(hand[:2]@obj[:2]/scale) if scale>1.e-8 else None,
                xy_travel_cm=float(scale),gap_cm=float(100*np.linalg.norm(finish[0]-finish[1])))


@torch.inference_mode()
def run(job):
    out,bench,g=job
    model=load_reader(out)
    ends,snaps,obs,*_=prefix(bench/"fresh"/"test"/str(g),history=True)
    tick=ends[0]
    assert not obs[tick-1,:2].any()
    initial,prev,_=snaps[tick]
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    grip=RetryGrip()
    predictions=[]
    def capture(s,action):
        clone=fork(s)
        mujoco.mj_forward(clone.model,clone.data)
        sensor.capture(clone,action)
    try:
        for t in range(tick-70,tick,10):
            s,a,_=snaps[t]
            capture(s,a)
        def policy(s,j):
            nonlocal prev
            capture(s,prev)
            x=sensor.features(record=False)
            robot=torch.from_numpy(x["proprio"])[None]
            landmarks=model.marks(torch.from_numpy(x["images"]))
            encoded=model.vector(landmarks[None],robot,torch.tensor([j]))
            predicted=model.predict(encoded)[0].numpy()
            velocity=intercept_velocity(predicted[:3],predicted[3:],robot[0,-1,-3:].numpy())
            prev=st._action_from(s,velocity,np.zeros(3),st.TAU_SECURE)
            prev[6]=grip.update(j,bool(robot[0,-1,2:4].any()))
            predictions.append(predicted.copy())
            return prev
        with recovery_opening(10):
            caught,actions,post=run_observed(fork(initial),policy)
    finally:
        sensor.close()
    ap,gap=physical_replay(initial,actions,post,caught)
    closes,excursions=openings(actions,ap)
    verified=bool(caught and actions[-1,6]>0 and excursions and excursions[-1]>=1.)
    row=read(bench/"retry"/f"{g}.json")
    with np.load(bench/"retry"/f"{g}.npz") as z:
        before=audit_progress(initial,z["actions"],z["post"])
    after=audit_progress(initial,actions,post)
    save_npz(out/"checks"/f"{g}.npz",actions=actions,post=post,predictions=predictions)
    return dict(group=g,old=row["caught"],caught=caught,retry=verified,attempts=1+len(closes),
                max_gap_mm=gap,ms=2*len(post),before=before,after=after)


def summarize(rows):
    # Evaluate 100 ms tracking only when both branches were still in flight
    # and the cylinder had at least 2 cm of horizontal motion in each branch.
    common=[r for r in rows if all(r[k]["ms"]==100 and r[k]["xy_travel_cm"]>=2 for k in ("after","before"))]
    def movement(k):
        d=[r[k]["projected_cm"] for r in common]
        return dict(n=len(d),same_direction=sum(v>0 for v in d),median_projected_cm=float(np.median(d)))
    return dict(total=len(rows),old=sum(r["old"] for r in rows),caught=sum(r["caught"] for r in rows),
                gained=sum(r["caught"] and not r["old"] for r in rows),lost=sum(r["old"] and not r["caught"] for r in rows),
                verified_retry=sum(r["retry"] for r in rows),before=movement("before"),after=movement("after"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("benchmark",type=Path)
    a=p.parse_args()
    ids=[r["group"] for r in read(a.benchmark/"fresh"/"primary2000.json")]
    assert len(set(ids))==len(ids)==200
    assert set(ids).isdisjoint(r["group"] for r in read(a.out/"training_manifest.json"))
    (a.out/"checks").mkdir(exist_ok=True)
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(run,[(a.out,a.benchmark,g) for g in ids])
    report=summarize(rows)
    write(a.out/"test_rows.json",rows)
    write(a.out/"closed_loop.json",report)
    print(report,flush=True)
    st.init(mp.Lock())
    for folder,example in [("same_impact",next(r for r in rows if r["group"]==3609270)),
        ("example_catch",max([r for r in rows if r["caught"]],key=lambda r:(r["retry"],not r["old"],r["ms"]),default=None))]:
        if example is None:continue
        dest=a.out/folder
        dest.mkdir(exist_ok=True)
        g=example["group"]
        render_verified(a.benchmark/"fresh",dest,g,"immediate","visual_intercept",
                        a.out/"checks"/f"{g}.npz",expected_caught=example["caught"],show_retries=True)
