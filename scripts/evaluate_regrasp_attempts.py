"""Reopen and reattempt within one fall, using tactile feedback and the frozen visual readout."""
import argparse
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from contact_trigger_expert import fork, mp, prefix, save_npz, st, write
from diagnose_truth_pursuit import contact_row
from imitate_verified_catches import apply_weights, features, load_head, load_model
from paired_random_releases import read
from post_loss import recovery_opening
from render_binary_grasp import render_verified
from train_binary_grasp import score_episode, until_event
from train_contact_policy import rollout


class RetryGrip:
    def __init__(self):
        self.opening=False
        self.since=0

    def update(self, step, touched):
        age=step-self.since
        # Give an ongoing contact a second tick to settle. When clear, reopen sooner.
        dwell=1 if (self.opening and touched) or (not self.opening and not touched) else 2
        if age>=dwell:
            self.opening=not self.opening
            self.since=step
        return -1. if self.opening else 1.


def physical_replay(start, actions, post, measure_gap):
    s=fork(start)
    finger_addr=s.model.jnt_qposadr[s.ids.finger_jnt]
    model=s.model
    pads=np.flatnonzero(np.isin(model.geom_bodyid,[s.ids.left_body,s.ids.right_body])
                         & (model.geom_contype!=0) & (model.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
    assert len(pads)>=2
    obj=s.ids.object_geom
    data=mujoco.MjData(model) if measure_gap else None
    gaps, aperture, rows=[],[],[]
    def sample(b):
        aperture.append(float(1000*b.data.qpos[finger_addr].sum()))
        if measure_gap:
            data.qpos[:]=b.data.qpos
            mujoco.mj_kinematics(model,data)
            gaps.append(1000*max(0.,min(mujoco.mj_geomDistance(model,data,int(k),obj,1.,None) for k in pads)))
    sample(s)
    def observe(b):
        if len(rows)<len(post):
            rows.append(contact_row(b))
            sample(b)
    with recovery_opening(10):
        for a in actions:
            st.step_legal(s,a,after_substep=observe)
    np.testing.assert_array_equal(rows,post)
    return np.array(aperture), max(gaps,default=None)


def openings(actions, aperture, previous=None):
    grip = actions[:, 6]
    if not len(grip):
        return [], []
    initial = grip[0] if previous is None else previous
    changed = np.flatnonzero(np.diff(np.r_[initial, grip] > 0))
    closes, excursions = [], []
    start = 0 if grip[0] < 0 else None
    for tick in changed:
        if grip[tick] < 0:
            start = tick
        elif start is not None:
            width = aperture[10 * start:10 * tick + 1]
            excursions.append(float(np.max(width - np.minimum.accumulate(width))))
            closes.append(int(tick))
            start = None
    return closes, excursions


def run(job):
    out,weights,g=job
    scene=out/"fresh"/"test"/str(g)
    ends,snaps,obs,*_=prefix(scene,history=True)
    tick=ends[0]
    assert not obs[tick-1,:2].any()
    core=load_model(weights.parent/"contact_policy68"/"candidate",256)
    old=load_head(weights.parent/"diverse72"/"six_xyz.pt")
    head=load_head(weights/"expanded.pt")
    rule=RetryGrip()
    step=0
    grip=1.
    def xyz(model,images,robot,plan):
        nonlocal step,grip
        grip=rule.update(step,bool(robot[0,-1,2:4].any()))
        x=features(model,images,robot)
        base=apply_weights(x,plan[:,0,:3],old) if step<6 else plan[:,0,:3]
        step+=1
        return apply_weights(x,base,head)
    def apply_grip(j,u):
        action=u.copy()
        action[3]=grip
        return action
    ok,act,trace=rollout(core,tick,snaps,xyz,1000,action_transform=apply_grip,recovery=until_event)
    end,caught,limited=score_episode(trace)
    assert ok==caught and not limited and act[0,6]==1.
    post=trace[:end+1]
    ap,gap=physical_replay(snaps[tick][0],act,post,caught)
    closes,excursions=openings(act,ap)
    # Count a successful retry only after physically reopening at least 1 mm
    # and sending a new close command, during its closing phase.
    genuine=bool(caught and act[-1,6]>0 and excursions and excursions[-1]>=1.)
    prev=read(out/"rows"/f"{g}.json")["expanded"]["caught"]
    base_gap=None
    if prev:
        with np.load(out/"expanded"/f"{g}.npz") as z:
            _,base_gap=physical_replay(snaps[tick][0],z["actions"],z["post"],True)
    d=out/"retry"
    save_npz(d/f"{g}.npz",actions=act,post=post,aperture_mm=ap)
    row=dict(group=g,caught=caught,baseline=prev,time_ms=2*(end+1),attempts=1+len(closes),
             closing=bool(act[-1,6]>0),reopened_mm=excursions,verified_retry=genuine,
             max_gap_mm=gap,baseline_max_gap_mm=base_gap)
    write(d/f"{g}.json",row)
    return g


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    out=a.out
    n=read(out/"fresh"/"plan.json")["goal"]
    dest=out/"retry"
    dest.mkdir(exist_ok=True)
    seen={int(f.stem) for f in dest.glob("*.json") if f.stem.isdecimal()}
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        while len(seen)<n:
            todo=[int(f.stem) for f in (out/"rows").glob("*.json") if f.stem.isdecimal() and int(f.stem) not in seen]
            if todo:
                seen.update(pool.imap_unordered(run,[(out,a.weights,g) for g in todo]))
            else:
                time.sleep(2)
    rows=[read(dest/f"{g}.json") for g in sorted(seen)]
    report=dict(n=n,caught=sum(r["caught"] for r in rows),
        gained=sum(r["caught"] and not r["baseline"] for r in rows),
        lost=sum(r["baseline"] and not r["caught"] for r in rows),
        retried=sum(bool(r["reopened_mm"]) for r in rows),
        physical_retries=sum(any(x>=1. for x in r["reopened_mm"]) for r in rows),
        verified_retry_catches=dict(Counter(r["attempts"] for r in rows if r["verified_retry"])),
        caught_while_opening=sum(r["caught"] and not r["closing"] for r in rows),
        max_attempts=max(r["attempts"] for r in rows))
    for key in ("max_gap_mm","baseline_max_gap_mm"):
        values=[r[key] for r in rows if r[key] is not None]
        report[key]=dict(maximum=max(values,default=None),over_10mm=sum(v>=10 for v in values))
    write(out/"retry_results.json",dict(summary=report,rows=rows))
    st.init(mp.Lock())
    successes=[r for r in rows if r["verified_retry"]]
    misses=[r for r in rows if r["attempts"]>=2 and not r["caught"]]
    for label,examples in [("retry_catch",successes),("retry_miss",misses)]:
        if examples:
            r=max(examples,key=lambda r:(r["attempts"],r["time_ms"]))
            d=out/label
            d.mkdir(exist_ok=True)
            render_verified(out/"fresh",d,r["group"],"immediate","expanded_retry",
                            dest/f"{r['group']}.npz",expected_caught=r["caught"],show_retries=True)
    print(report,flush=True)
