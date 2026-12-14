"""Distill verified post-miss demonstrations into a small head on the frozen visual reader."""
import argparse
from functools import lru_cache
from pathlib import Path
import mujoco
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from contact_trigger_expert import fork,mp,prefix,save_npz,st,write
from controllers.recovery.action_map import AIRBORNE_V3,hand_translation
from diagnose_truth_pursuit import run_observed
from evaluate_regrasp_attempts import openings,physical_replay
from evaluate_timed_intercept import planner,GatedGrip
from paired_random_releases import read
from post_loss import recovery_opening
from run_visual_intercept import FULL_ARM_CAMERA,Sensor,load_reader


def head():
    return nn.Sequential(nn.Linear(16,32),nn.Tanh(),nn.Linear(32,4))


@lru_cache(2)
def fitted(out):
    params=torch.load(out/"retry_head.pt",map_location="cpu",weights_only=True)
    net=head();net.load_state_dict(params["state"])
    return net.eval(),params


def inputs(pred,robot,step,age,prev):
    return np.r_[pred[:3]/.10,pred[3:],robot[-3:],robot[[2,3,12]],min(step,18)/8,
                 min(age,12)/5,prev[6],np.linalg.norm(pred[:3])/.10].astype(np.float32)


@torch.inference_mode()
def simulate(job, *, checks_dir=None):
    out,folder,g,tag,source=job
    runs=out.parent
    model=load_reader(runs/"visual_intercept81")
    response=planner(runs/"timed_intercept82")
    ends,snaps,*_=prefix(folder,history=True)
    t=ends[0];initial,prev,_=snaps[t]
    sensor=Sensor(camera=FULL_ARM_CAMERA);gate=GatedGrip()
    data=[];rgbs=[];states=[];indexes=[];targets=[]
    j0=None
    close_run=0
    if source:
        with np.load(source) as z:
            teacher,expected,begin=z["actions"],z["post"],int(z["first_open"])
    def capture(s,a):
        sample=fork(s);mujoco.mj_forward(sample.model,sample.data);sensor.capture(sample,a)
    try:
        for k in range(t-70,t,10):capture(*snaps[k][:2])
        def policy(s,j):
            nonlocal prev,j0,close_run
            capture(s,prev)
            obs=sensor.features(record=False)
            robot=torch.from_numpy(obs["proprio"])[None]
            marks=model.marks(torch.from_numpy(obs["images"]))
            pred=model.predict(model.vector(marks[None],robot,torch.tensor([j])))[0].numpy()
            state=robot[0,-1].numpy()
            rot=s.data.xmat[s.ids.hand_body].reshape(3,3)
            target=response.forecast(pred[:3],pred[3:],state[-3:],rot)
            cmd=st._action_from(s,rot@response.command(target),np.zeros(3),st.TAU_SECURE)
            near=response.near_at_closure(target,hand_translation(cmd,AIRBORNE_V3),pred[:3]@rot,state[12]*.04)
            touch=bool(state[2:4].any())
            cmd[6]=gate.act(j,touch,near)
            if j0 is None:
                enter=(j==begin) if source else (j>=1 if tag=="early" else cmd[6]<0)
                if enter:j0=j
            if j0 is not None:
                x=inputs(pred,state,j,j-j0,prev)
                if source:
                    data.append(x)
                    if not rgbs:rgbs.extend(obs["images"][:-1].copy())
                    rgbs.append(obs["images"][-1].copy())
                    indexes.append(list(range(len(rgbs)-8,len(rgbs))))
                    states.append(obs["proprio"].copy())
                    targets.append(teacher[j,[0,1,2,6]])
                else:
                    net,params=fitted(out)
                    y=net(((torch.from_numpy(x)-params["mean"])/params["scale"]).clamp(-5,5)).numpy()
                    cmd[:3]=np.clip(y[:3],-1,1)
                    cmd[6]=1. if j>j0 and (y[3]>=0 or touch) and (close_run<2 or touch) else -1.
                    close_run=close_run+1 if cmd[6]>0 else 0
            prev=teacher[j].copy() if source else cmd
            return prev
        with recovery_opening(10):ok,actions,post=run_observed(fork(initial),policy)
    finally:sensor.close()
    if source:
        assert ok and len(data)>1
        np.testing.assert_array_equal(post,expected)
        np.testing.assert_array_equal(actions,teacher)
        save_npz(out/"demonstrations"/f"{tag}_{g}.npz",x=data,y=targets,frames=rgbs,indices=indexes,
                 robot=states,release_actions=teacher,release_contacts=expected,first_open=begin,group=g)
        return dict(group=g,tag=tag,steps=len(data))
    ap,gap=physical_replay(initial,actions,post,ok)
    closes,mm=openings(actions,ap)
    genuine=bool(ok and actions[-1,6]>0 and mm and mm[-1]>=1.)
    dest = out/"student_checks" if checks_dir is None else checks_dir
    save_npz(dest/f"{g}_{tag}.npz",actions=actions,post=post)
    return dict(group=g,tag=tag,caught=ok,retry=genuine,ms=2*len(post),gap_mm=gap,attempts=len(closes)+1)


def fit(out,episodes):
    assert episodes and all(r["tag"] in ("train","train_early") for r in episodes)
    xs=[];ys=[];ws=[]
    for r in episodes:
        with np.load(out/"demonstrations"/f"{r['tag']}_{r['group']}.npz") as z:
            xs.append(z["x"]);ys.append(z["y"]);ws.extend([1/len(z["y"])]*len(z["y"]))
    x,y,w=[torch.from_numpy(np.asarray(a,dtype=np.float32)) for a in (np.concatenate(xs),np.concatenate(ys),ws)]
    w=w/w.sum();mean=(w[:,None]*x).sum(0);scale=(w[:,None]*(x-mean).square()).sum(0).sqrt().clamp_min(.15)
    x=((x-mean)/scale).clamp(-5,5)
    torch.manual_seed(83091);net=head();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
    for _ in range(150):
        p=net(x);loss=F.smooth_l1_loss(p[:,:3],y[:,:3],reduction="none").mean(1)
        loss+=F.binary_cross_entropy_with_logits(p[:,3],(y[:,3]+1)/2,reduction="none")
        objective=(loss*w).sum();opt.zero_grad();objective.backward();opt.step()
    torch.save(dict(mean=mean,scale=scale,state=net.state_dict()),out/"retry_head.pt")
    write(out/"fit.json",dict(groups=len({r["group"] for r in episodes}),trajectories=len(episodes),steps=len(y),loss=float(objective.detach()),episodes=episodes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    p.add_argument("stage",choices=["fit","compare","fresh"]);a=p.parse_args();out=a.out
    torch.set_num_threads(1)
    if a.stage=="fit":
        (out/"demonstrations").mkdir(exist_ok=True)
        roots={r["group"]:Path(r["root"])/"train" for r in read(out.parent/"visual_intercept81"/"training_manifest.json")}
        jobs=[(out,roots[r["group"]]/str(r["group"]),r["group"],tag,out/tag/f"{r['group']}.npz")
              for tag in ("train","train_early") for r in read(out/(tag+"_expert.json")) if r["hit"]]
    else:
        (out/"student_checks").mkdir(exist_ok=True)
        root=(out.parent/"paired200_80" if a.stage=="compare" else out.parent/"timed_intercept82")/"fresh"
        groups=[r["group"] for r in read(root/"primary2000.json")]
        assert {r["group"] for r in read(out/"fit.json")["episodes"]}.isdisjoint(groups)
        tags=["early","deferred"] if a.stage=="compare" else [read(out/"locked.json")["tag"]]
        jobs=[(out,root/"test"/str(g),g,tag,None) for g in groups for tag in tags]
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:results=pool.map(simulate,jobs)
    if a.stage=="fit":
        fit(out,results);print(read(out/"fit.json"),flush=True)
    else:
        baseline={r["group"]:r["results"]["both"] for r in read(out.parent/"timed_intercept82"/(a.stage+"_rows.json"))}
        report={}
        for tag in tags:
            rows=[r for r in results if r["tag"]==tag]
            report[tag]=dict(n=len(rows),caught=sum(r["caught"] for r in rows),retry=sum(r["retry"] for r in rows),
                gained=sum(r["caught"] and not baseline[r["group"]]["caught"] for r in rows),
                lost=sum(baseline[r["group"]]["caught"] and not r["caught"] for r in rows))
        write(out/(a.stage+"_student_rows.json"),results)
        write(out/(a.stage+"_student.json"),report)
        if a.stage=="compare":
            best=max(tags,key=lambda k:(report[k]["caught"],report[k]["retry"],k=="deferred"))
            write(out/"locked.json",dict(tag=best))
        print(report,flush=True)
