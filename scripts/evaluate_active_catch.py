"""Closed-loop evaluation and paired controls on held-out replayable releases."""
import argparse
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mujoco
import numpy as np
import torch

import collect_random_positions as collector
from collect_random_positions import (fast_contact, first_event, fork, history, measure, mp,
                                      physical_replay, recovery_opening, st, write)
from contact_trigger_expert import save_npz
from evaluate_timed_intercept import planner
from learn_unified_grasp import features,apply_action,weights
from pack_position_data import read,digest
from run_visual_intercept import FULL_ARM_CAMERA,Sensor
from strict_airborne_data import airborne_ms,is_clear
from train_active_catch import encode,policy,MotionReader


def init(lock):
    torch.set_num_threads(1)
    st.init(lock)


@lru_cache(6)
def load(out):
    info=read(out/"fit.json")
    assert digest(out/"policy.pt")==info["sha256"] and digest(out/"reader.pt")==info["reader_sha256"]
    p=torch.load(out/"policy.pt",map_location="cpu",weights_only=True)
    reader=MotionReader()
    if not info.get("include_motion",True):
        reader.motion=None
        assert info["input_dim"]==200
    reader.load_state_dict(torch.load(out/"reader.pt",map_location="cpu",weights_only=True))
    head=policy(info["input_dim"])
    head.load_state_dict(p["weights"])
    return reader.eval(),head.eval(),p


def rollout(initial,control,limit=100):
    b=fork(initial);actions=[];rows=[]
    with recovery_opening(10):
        for j in range(limit):
            u=control(b,j)
            assert u.shape==(7,) and np.isfinite(u).all() and abs(u).max()<=1
            actions.append(u.copy())
            recent=[]
            st.step_legal(b,u,after_substep=lambda s:recent.append(fast_contact(s)))
            event=first_event(recent)
            if event is not None:
                rows.extend(recent[:event[0]+1])
                break
            rows.extend(recent)
    return np.asarray(actions),np.asarray(rows)


def score(initial,cmd,post,contacts,tick):
    event=first_event(post)
    result=dict(caught=False,active=False,double=False,timeout=event is None,
                steps=len(cmd),ms=2*len(post),first_open=bool(cmd[0,6]<0))
    if not event or not event[1]:
        return result
    assert event[0]==len(post)-1
    aperture,gap=physical_replay(initial,cmd,post,True)
    stats=measure(cmd,aperture)
    result.update(caught=True,free_ms=airborne_ms(contacts,post,tick),max_gap_mm=gap)
    if stats and is_clear(result):
        result.update(active=True,double=len(stats["close_ms"])>=2,**stats)
    return result


@torch.inference_mode()
def run_policy(out,mode,snaps,tick,*,observe_state=None):
    reader,net,p=load(out)
    old=mode=="previous"
    if old:
        net,p=weights(out.parent/"joint_policy88"/"frozen")
        response=planner(out.parent/"timed_intercept82")
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    sensor.renderer=collector._renderer
    def capture(s,prev):
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,prev)
        collector._renderer=sensor.renderer
    for t in range(tick-70,tick,10):
        capture(*snaps[t])
    initial,prev=snaps[tick]
    marks=None
    def control(s,j):
        nonlocal marks,prev
        capture(s,prev)
        obs=sensor.features(record=False)
        rgb=torch.from_numpy(obs["images"])
        if mode=="black":
            rgb=torch.zeros_like(rgb)
        marks=reader.marks(rgb) if marks is None else torch.cat((marks[1:],reader.marks(rgb[-1:])))
        if mode=="repeat_latest":
            marks=marks[-1:].expand(8,-1)
        robot=torch.from_numpy(obs["proprio"])[None]
        step=torch.tensor([j])
        if old:
            pred=reader.predict(reader.vector(marks[None],robot,step))[0]
            rot=s.data.xmat[s.ids.hand_body].reshape(3,3)
            target=response.forecast(pred[:3].numpy(),pred[3:].numpy(),robot[0,-1,-3:].numpy(),rot)
            baseline=st._action_from(s,rot@response.command(target),np.zeros(3),st.TAU_SECURE)
            x=features(marks,pred,robot[0],j)
            prev=apply_action(net(((x-p["mean"])/p["scale"]).clamp(-6,6)).numpy(),baseline)
        else:
            x=encode(reader,marks[None],robot,step,include_motion=reader.motion is not None)
            if observe_state is not None:
                observe_state(s,j,x[0].numpy().copy())
            y=net(((x-p["mean"])/p["std"]).clamp(-6,6))[0]
            prev=np.zeros(7)
            if mode!="grip_only":
                prev[:3]=y[:3].tanh().numpy()
            prev[6]=1 if y[3]>=0 else -1
        return prev
    return rollout(initial,control)


def mask_motion(a):
    u=a.copy()
    u[:3]=0
    return u


def evaluate_scene(out,snaps,tick,contacts,modes):
    initial=snaps[tick][0]
    results={};arrays={}
    for mode in modes:
        cmd,post=run_policy(out,mode,snaps,tick)
        result=score(initial,cmd,post,contacts,tick)
        arrays[mode+"_actions"]=cmd
        arrays[mode+"_trace"]=post
        if mode=="network" and result["active"]:
            # Replay exactly the same jaw commands but remove XYZ. Score at the
            # same physical deadline, including the final partial 20 ms interval.
            idle,idle_post=rollout(initial,lambda s,j:mask_motion(cmd[j]),len(cmd))
            event=first_event(idle_post[:len(post)])
            result["needed_motion"]=not (event and event[1])
            arrays["matched_grip_trace"]=idle_post
        results[mode]=result
    return results,arrays


def heldout(job):
    out,stage,row,modes=job
    dest=out/stage
    g=row["group"]
    marker=dest/f"{g}.json"
    if marker.exists():
        result=read(marker)
        assert list(result["results"])==modes and (dest/f"{g}.npz").exists()
        return result
    path=out.parent/"random_positions92"/"verified"/row["shard"]
    assert row["shard"].startswith("remote_")
    with TemporaryDirectory() as tmp, ZipFile(path) as z:
        folder=Path(tmp)
        (folder/"start.npz").write_bytes(z.read(f"start/{g}.npz"))
        with np.load(BytesIO(z.read(f"demos/{g}.npz"))) as d:
            tick=int(d["release_tick"]);contacts=d["contacts"]
            snaps=history(folder,d["pre"],d["approach"],row["strike"],contacts,tick)
            initial=snaps[tick][0]
            np.testing.assert_array_equal(initial.data.qpos,d["release_qpos"])
            np.testing.assert_array_equal(initial.data.qvel,d["release_qvel"])
            oracle=score(initial,d["actions"],d["post"],contacts,tick)
            assert oracle["active"] and oracle["free_ms"]==row["free_ms"]
            assert oracle["close_ms"]==row["close_ms"]
            assert abs(oracle["max_gap_mm"]-row["max_gap_mm"])<1e-7
    results,data=evaluate_scene(out,snaps,tick,contacts,modes)
    save_npz(dest/f"{g}.npz",**data)
    record=dict(group=g,expert=oracle,results=results)
    write(marker,record)
    return record


def summary(rows,modes):
    report=dict(n=len(rows))
    if all("expert" in r for r in rows):
        report["expert"]=sum(r["expert"]["active"] for r in rows)
    for name in modes:
        results=[r["results"][name] for r in rows]
        report[name]={k:sum(bool(r.get(k)) for r in results) for k in
                      ("caught","active","double","first_open","timeout","needed_motion")}
        if name!="network":
            pairs=[(r["results"]["network"]["active"],r["results"][name]["active"]) for r in rows]
            report[name].update(network_only=sum(a and not b for a,b in pairs),
                                control_only=sum(b and not a for a,b in pairs))
    return report


def run(out,stage,workers):
    ids=read(out/"split.json")
    assert not set(ids["test"])&set(ids["train"]+ids["validation"])
    assert not set(ids["train"])&set(ids["validation"])
    lookup={r["group"]:r for r in read(out.parent/"random_positions92/verified/strict_training.json")}
    modes=["network","black","grip_only","previous"]
    (out/stage).mkdir(exist_ok=True)
    jobs=[(out,stage,lookup[g],modes) for g in ids[stage]]
    with mp.Pool(workers,init,(mp.Lock(),)) as pool:
        rows=pool.map(heldout,jobs,chunksize=1)
    assert len(rows)==len(set(r["group"] for r in rows))==len(ids[stage])
    report=summary(rows,modes)
    write(out/f"{stage}_rows.json",rows)
    write(out/f"{stage}_summary.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=["validation","test"])
    p.add_argument("--workers",type=int,default=12)
    a=p.parse_args()
    run(a.out,a.stage,a.workers)
