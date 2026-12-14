"""Build paired hold/retry labels at the same 20 ms decision; export replayed visual demonstrations."""
import argparse
import os
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED,ZipFile

import mujoco
import numpy as np

from contact_trigger_expert import fork,mp,prefix,save_npz,st,write
from diagnose_truth_pursuit import contact_row,run_observed
from feedback_intercept import feedback
from paired_random_releases import read
from post_loss import recovery_opening
from run_visual_intercept import FULL_ARM_CAMERA,Sensor
from search_second_intercepts import AIMS,pinch_distance,pursue
from train_binary_grasp import first_event


def label(hold,retry):
    return ("both" if retry else "hold_only") if hold else ("retry_only" if retry else "neither")


def common_history(snaps, tick, decision, first_action):
    sensor = Sensor(camera=FULL_ARM_CAMERA)
    frames, robot = [], []
    def capture(sim, previous):
        sample = fork(sim)
        mujoco.mj_forward(sample.model, sample.data)
        sensor.capture(sample, previous)
        frames.append(sensor.frames[-1].copy())
        robot.append(sensor.proprio[-1].copy())
    try:
        for t in range(tick - 70, tick + 1, 10):
            capture(*snaps[t][:2])
        capture(decision, first_action)
        sensor.features(record=False)  # checks the timestamps of the common window
        return np.stack(frames), np.stack(robot)
    finally:
        sensor.close()


def share_prefix(frames, states, common):
    images, robot = common
    np.testing.assert_array_equal(states[:9], robot)
    for actual, shared in zip(frames[:9], images):
        # Independent GPU render contexts can round a few subpixels differently.
        mae = np.abs(actual.astype(np.int16) - shared).mean()
        if mae > .05:
            raise ValueError(f"Replay image differs from shared prefix by {mae:.3f} intensity levels")
    frames[:9] = images


def replay_demo(initial,snaps,tick,actions,expected,file,common,decision_step=1):
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    frames=[];states=[];prev=snaps[tick][1]
    def capture(s,a):
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,a)
        frames.append(sensor.frames[-1].copy());states.append(sensor.proprio[-1].copy())
    try:
        for t in range(tick-70,tick,10):capture(*snaps[t][:2])
        def policy(s,j):
            nonlocal prev
            capture(s,prev);prev=actions[j]
            return prev
        with recovery_opening(10):
            ok,cmd,post=run_observed(fork(initial),policy)
    finally:sensor.close()
    assert ok and first_event(post)==(len(post)-1,True)
    np.testing.assert_array_equal(cmd,actions);np.testing.assert_array_equal(post,expected)
    share_prefix(frames,states,common)
    idx=np.arange(len(actions))[:,None]+np.arange(8)
    save_npz(file,frames=np.stack(frames),indices=idx,robot=np.stack(states)[idx],
             actions=actions,post=post,grams=80,decision_step=decision_step)
    return frames,states


def command(s,aim):
    if len(aim)==2:return pursue(s,aim)
    h,offset,gain=aim
    return feedback(s,(h,gain,1.4,0.,offset,.025,.025,1.,.5),True,False)[0]


def collect(job):
    root,out,g=job
    marker=out/"pairs"/f"{g}.json"
    if marker.is_file():return read(marker)
    with np.load(out/"checks"/f"{g}_keep.npz") as z:hold,hold_post=z["actions"],z["post"]
    ok=read(out/"holds"/f"{g}.json")["caught"]
    assert first_event(hold_post)==(len(hold_post)-1,ok) and (hold[:,6]==1).all()
    if len(hold_post)<=10:
        result=dict(group=g,label="ended_before_decision",caught=ok,ms=2*len(hold_post))
        write(marker,result);return result
    folder=root/"train"/str(g)
    ends,snaps,*rest=prefix(folder,history=True)
    assert rest[-1]["ball_mass_kg"]==.08
    tick=ends[0];initial=snaps[tick][0]
    start=fork(initial);prefix_rows=[]
    with recovery_opening(10):
        st.step_legal(start,hold[0],after_substep=lambda s:prefix_rows.append(contact_row(s)))
    np.testing.assert_array_equal(prefix_rows,hold_post[:10])
    assert first_event(prefix_rows) is None
    # Save the actual 8 past frames at the decision, common to both branches.
    common = common_history(snaps, tick, start, hold[0])
    save_npz(out/"pairs"/f"{g}.npz", images=common[0][1:], robot=common[1][1:], first_action=hold[0])
    n=0;winner=None
    aims=(*AIMS,None,(.02,-.015,65.),(.02,.015,65.),(.10,-.023,55.),(.10,.023,55.))
    with recovery_opening(10):
        for aim in aims:
            b=fork(start);opened=[];opened_trace=[]
            adr=b.model.jnt_qposadr[b.ids.finger_jnt]
            width=lambda s:float(1000*s.data.qpos[adr].sum())
            apertures=[width(b)]
            def drive(s,j):
                return command(s,aim) if aim is not None else hold[min(1+j,len(hold)-1)].copy()
            for j in range(24):
                if j and apertures[-1]-min(apertures)>=1 and (j<=2 or pinch_distance(b)<.14):
                    def close(s,k):
                        u=drive(s,j+k);u[6]=1.
                        return u
                    caught,cmd,trace=run_observed(fork(b),close)
                    n+=1
                    if caught:
                        actions=np.vstack([hold[:1],opened,cmd])
                        post=np.vstack([prefix_rows,opened_trace,trace])
                        winner=(actions,post,j,apertures[-1]-min(apertures),aim)
                        break
                u=drive(b,j);u[6]=-1.
                opened.append(u.copy());recent=[]
                st.step_legal(b,u,after_substep=lambda s:recent.append(contact_row(s)))
                opened_trace.extend(recent);apertures.append(width(b))
                if first_event(recent) is not None:break
            if winner:break
    result=dict(group=g,label=label(ok,winner is not None),hold_caught=ok,
                retry_caught=winner is not None,hold_event_ms=2*len(hold_post),retry_branches=n)
    if ok:replay_demo(initial,snaps,tick,hold,hold_post,out/"demonstrations"/f"{g}_hold.npz",common)
    if winner:
        actions,trace,j,gap,aim=winner
        replay_demo(initial,snaps,tick,actions,trace,out/"demonstrations"/f"{g}_retry.npz",common)
        result.update(reclose_ms=20*(j+1),catch_ms=2*len(trace),reopened_mm=gap,aim=aim)
    write(marker,result);return result


def package(out,rows):
    counts=Counter(r["label"] for r in rows)
    eligible=[r for r in rows if "retry_caught" in r]
    files=[out/"scenes.json"]
    for r in eligible:
        g=r["group"];files.append(out/"pairs"/f"{g}.npz")
        for kind in ("hold","retry"):
            if not r[kind+"_caught"]:continue
            f=out/"demonstrations"/f"{g}_{kind}.npz"
            with np.load(f) as z,np.load(out/"pairs"/f"{g}.npz") as pair:
                assert z["frames"].shape[1:]==(256,256,3) and z["robot"].shape[1:]==(8,54)
                np.testing.assert_array_equal(z["frames"][z["indices"][1]],pair["images"])
                np.testing.assert_array_equal(z["robot"][1],pair["robot"])
                assert first_event(z["post"])==(len(z["post"])-1,True)
                if kind=="retry":assert z["actions"][1,6]==-1 and r["reopened_mm"]>=1
            files.append(f)
    report=dict(scenes=len(rows),paired=len(eligible),outcomes=dict(counts),
                positive_trajectories=sum(r["hold_caught"]+int(r["retry_caught"]) for r in eligible),
                retry_successes=sum(r["retry_caught"] for r in eligible),retry_branches=sum(r["retry_branches"] for r in eligible))
    write(out/"manifest.json",dict(summary=report,rows=rows))
    files.append(out/"manifest.json")
    dest=out/"paired_decisions.zip"
    staged = dest.with_suffix(f".{os.getpid()}.partial.zip")
    try:
        with ZipFile(staged, "w", compression=ZIP_STORED) as z:
            for f in files:
                z.write(f, f.relative_to(out))
        with ZipFile(staged) as z:
            assert z.testzip() is None
        staged.replace(dest)
    finally:
        staged.unlink(missing_ok=True)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);a=p.parse_args()
    out=a.out
    scene=read(out/"scenes.json");root=Path(scene["source"])
    ids=scene["groups"];seen=set()
    with mp.Pool(10,st.init,(mp.Lock(),)) as pool:
        while len(seen)<len(ids):
            todo=[g for g in ids if g not in seen and (out/"holds"/f"{g}.json").is_file()]
            if todo:
                for r in pool.imap_unordered(collect,[(root,out,g) for g in todo]):
                    seen.add(r["group"])
            else:time.sleep(2)
    package(out,[read(out/"pairs"/f"{g}.json") for g in ids])
