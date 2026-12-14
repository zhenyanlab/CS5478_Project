"""Compare reachable intercept points and closure timed by predicted fingertip arrival."""
import argparse
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch

from calibrate_intercept_response import HORIZONS
from contact_trigger_expert import fork,mp,prefix,save_npz,st,write
from controllers.recovery.action_map import AIRBORNE_V3,hand_translation
from envs.outcomes.physical_recovery import SCALE_AP
from diagnose_truth_pursuit import run_observed
from evaluate_regrasp_attempts import RetryGrip,openings,physical_replay
from paired_random_releases import read
from post_loss import recovery_opening
from run_visual_intercept import FULL_ARM_CAMERA,Sensor,intercept_velocity,load_reader
from render_binary_grasp import render_verified

MIN_CMD=np.array([-1.,-1.,-1.])
MAX_CMD=np.array([1.,1.,3.8])
# Tolerances in hand axes: along the finger pads, across the jaws, and in depth.
WINDOW=np.array([.034,.025,.033])
MODES=("baseline","chase","timing","both","delay")


class ArrivalPlanner:
    def __init__(self,params):
        self.coef=np.array(params["coef"])
        self.matrix=self.coef[4:].transpose(1,2,0)
        self.inv=np.linalg.pinv(self.matrix)
        self.speed=params["finger_speed"]
        self.nominal=params["grip_nominal"]
        self.close_ms=params.get("close_ms_median")

    def forecast(self,rel,vel,hand_v,rotation):
        targets=(rel+HORIZONS[:,None]*vel+
                 .5*HORIZONS[:,None]**2*np.array([0.,0.,-9.81]))@rotation
        drift=np.einsum("i,ihk->hk",np.r_[1.,hand_v@rotation],self.coef[:4])
        return targets-drift

    def command(self,required):
        u=np.einsum("hij,hj->hi",self.inv,required)
        u=np.clip(u,MIN_CMD,MAX_CMD)
        residual=required-np.einsum("hij,hj->hi",self.matrix,u)
        miss=np.linalg.norm(residual/WINDOW,axis=1)
        feasible=np.flatnonzero(miss<=1.)
        i=feasible[0] if len(feasible) else np.argmin(miss)
        return u[i]

    def near_at_closure(self,required,cmd,initial_rel,ap):
        close_time=np.clip((ap-self.nominal)/self.speed,.008,.12)
        residual=required-self.matrix@cmd
        times=np.r_[0.,HORIZONS]
        path=np.vstack([initial_rel,residual])
        err=np.array([np.interp(close_time,times,axis) for axis in path.T])
        return np.linalg.norm(err/WINDOW)<=1.


class GatedGrip:
    def __init__(self):
        self.closed=True
        self.changed=0

    def act(self,j,touch,near):
        if self.closed:
            if j-self.changed>=2 and not (touch or near):
                self.closed=False
                self.changed=j
        elif touch or near:
            self.closed=True
            self.changed=j
        return 1. if self.closed else -1.


def continuous_grip(previous, left, right, aperture, grasp_aperture, near):
    """Choose from the current observation, at every tick of the fall."""
    if left or right:
        return 1.
    # Apertures are the mean travel of the two fingers, in metres.
    # Leave 1 mm of clearance on each side before reversing an opening motion.
    threshold = grasp_aperture + (.001 if previous < 0 else -.001)
    return 1. if near and aperture >= threshold else -1.


class EmptyGripConfirmation:
    def __init__(self, closing_ms):
        self.settling_steps = int(np.ceil(closing_ms / 20))
        self.empty_steps = 0

    def apply(self, previous, requested):
        if previous > 0 and requested < 0:
            self.empty_steps += 1
            if self.empty_steps <= self.settling_steps:
                return 1.
        else:
            self.empty_steps = 0
        return requested


@lru_cache(1)
def planner(out):
    return ArrivalPlanner(read(out/"response.json"))


@torch.inference_mode()
def run_case(job, *, split="test", shared_first=None, learned_control=None, checks_dir=None,
             diagnostic_motion=None, vision_reader=None):
    out,root,g,modes=job
    if "learned_unified" in modes and learned_control is None:
        raise ValueError("The learned policy needs its trained action head")
    ends,snaps,obs,*_=prefix(root/split/str(g),history=True)
    tick=ends[0]
    assert not obs[tick-1,:2].any()
    initial,initial_action,_=snaps[tick]
    model=load_reader(out.parent/"visual_intercept81") if vision_reader is None else vision_reader
    response=planner(out if (out/"response.json").exists() else out.parent/"timed_intercept82")
    results={}
    for mode in modes:
        gate=GatedGrip()
        if mode in ("continuous_settled", "learned_unified"):
            confirmation=EmptyGripConfirmation(response.close_ms)
        retry=RetryGrip()
        if mode=="delay":retry.since=1
        previous=initial_action
        sensor=Sensor(camera=FULL_ARM_CAMERA)
        def frame(s,a):
            sample=fork(s)
            mujoco.mj_forward(sample.model,sample.data)
            sensor.capture(sample,a)
        try:
            for t in range(tick-70,tick,10):
                frame(*snaps[t][:2])
            def policy(s,j):
                nonlocal previous
                frame(s,previous)
                x=sensor.features(record=False)
                robot=torch.from_numpy(x["proprio"])[None]
                marks=model.marks(torch.from_numpy(x["images"]))
                pred=model.predict(model.vector(marks[None],robot,torch.tensor([j])))[0].numpy()
                if diagnostic_motion is not None:
                    pred=diagnostic_motion(s,j,pred)
                rel,vel=pred[:3],pred[3:]
                hand_v=robot[0,-1,-3:].numpy()
                rot=s.data.xmat[s.ids.hand_body].reshape(3,3)
                target=response.forecast(rel,vel,hand_v,rot)
                v=rot@response.command(target) if mode in ("chase","both","keep","continuous","continuous_settled","learned_unified") else intercept_velocity(rel,vel,hand_v)
                last_grip=previous[6]
                previous=st._action_from(s,v,np.zeros(3),st.TAU_SECURE)
                touch=bool(robot[0,-1,2:4].any())
                if mode in ("timing","both","continuous","continuous_settled","learned_unified"):
                    local=hand_translation(previous,AIRBORNE_V3)
                    aperture=float(robot[0,-1,12])*SCALE_AP
                    near=response.near_at_closure(target,local,rel@rot,aperture)
                    if mode in ("continuous","continuous_settled","learned_unified"):
                        left,right=robot[0,-1,2:4].tolist()
                        previous[6]=continuous_grip(last_grip,left,right,aperture,response.nominal,near)
                        if mode in ("continuous_settled", "learned_unified"):
                            previous[6]=confirmation.apply(last_grip,previous[6])
                    else:
                        previous[6]=gate.act(j,touch,near)
                elif mode=="keep":
                    previous[6]=1.
                else:
                    previous[6]=retry.update(j,touch)
                if learned_control is not None:
                    previous = learned_control(mode, marks, pred, robot, j, previous)
                if j==0 and shared_first is not None:
                    previous=shared_first.copy()
                return previous
            with recovery_opening(10):
                caught,act,post=run_observed(fork(initial),policy)
        finally:
            sensor.close()
        ap,gap=physical_replay(initial,act,post,caught)
        closes,excursions=openings(act,ap,previous=initial_action[6])
        genuine=bool(caught and act[-1,6]>0 and excursions and excursions[-1]>=1.)
        dest=out/"checks" if checks_dir is None else checks_dir
        save_npz(dest/f"{g}_{mode}.npz",post=post,actions=act)
        results[mode]=dict(caught=caught,verified_retry=genuine,attempts=len(closes)+1,ms=2*len(post),gap_mm=gap)
        if mode in ("continuous","continuous_settled","learned_unified"):
            results[mode].update(physical_reclosures=sum(w>=1. for w in excursions),steps=len(act))
    return dict(group=g,results=results)


def summary(rows,modes):
    out={}
    for mode in modes:
        pairs=[(r["results"]["baseline"]["caught"],r["results"][mode]["caught"]) for r in rows]
        out[mode]=dict(n=len(rows),caught=sum(b for a,b in pairs),gained=sum(b>a for a,b in pairs),
                       lost=sum(b<a for a,b in pairs),retry=sum(r["results"][mode]["verified_retry"] for r in rows))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("stage",choices=["compare","fresh"])
    a=p.parse_args();out=a.out
    old=out.parent/"paired200_80"/"fresh"
    root=old if a.stage=="compare" else out/"fresh"
    cases=[r["group"] for r in read(root/"primary2000.json")]
    assert len(cases)==len(set(cases))==(200 if a.stage=="compare" else 48)
    trained={r["group"] for r in read(out.parent/"visual_intercept81"/"training_manifest.json")}
    assert trained.isdisjoint(cases)
    if a.stage=="compare":
        modes=["chase","timing","both"]
    else:
        locked=read(out/"locked.json")["selected"]
        assert set(cases).isdisjoint(r["group"] for r in read(old/"primary2000.json"))
        modes=list(dict.fromkeys(["baseline",locked,"both"]))
    (out/"checks").mkdir(exist_ok=True)
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(run_case,[(out,root,g,modes) for g in cases])
    if a.stage=="compare":
        previous=read(out.parent/"visual_intercept81"/"test_rows.json")
        assert [r["group"] for r in rows]==[r["group"] for r in previous]
        for r,base in zip(rows,previous):
            r["results"]["baseline"]=dict(caught=base["caught"],verified_retry=base["retry"])
        modes=["baseline"]+modes
    report=summary(rows,modes)
    write(out/(a.stage+"_summary.json"),report)
    write(out/(a.stage+"_rows.json"),rows)
    print(report,flush=True)
    if a.stage=="compare":
        selected=max(modes,key=lambda k:(report[k]["caught"],report[k]["retry"]))
        write(out/"locked.json",dict(selected=selected))
    elif locked!="baseline":
        gains=[r for r in rows if r["results"][locked]["caught"] and not r["results"]["baseline"]["caught"]]
        if gains:
            r=max(gains,key=lambda r:(r["results"][locked]["verified_retry"],r["results"][locked]["ms"]))
            st.init(mp.Lock())
            render_verified(root,out,r["group"],"immediate",locked,out/"checks"/f"{r['group']}_{locked}.npz",show_retries=True)
