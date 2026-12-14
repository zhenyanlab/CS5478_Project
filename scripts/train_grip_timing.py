"""Train a state-dependent time to close, with terminal grasp rewards only."""
import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import fork, mp, prefix, save_npz, st, write
from fit_initial_translation import initial_xyz, load_head
from relational61 import load_model
from train_binary_grasp import first_event, score_episode, until_event
from train_contact_policy import rollout

LAST=8


def grip_command(command,closed):
    changed=command.copy()
    changed[3]=1. if closed else -1.
    return changed


def observation(hidden, raw, step):
    return torch.cat((hidden.flatten(),hidden.new_tensor([float(raw),step/LAST])))


def close_probabilities(logits):
    """Probability of closing at each decision, with remaining mass at the last one."""
    hazard=logits.sigmoid()
    remaining=torch.cumprod(1-hazard,dim=-1)
    before=torch.cat((torch.ones_like(hazard[:,:1]),remaining[:,:-1]),dim=-1)
    return torch.cat((before*hazard,remaining[:,-1:]),dim=-1)


def train_scene(job):
    root,base,previous,out,g=job
    path=out/"branches"/f"{g}.npz"
    if path.exists():
        with np.load(path) as z:return dict(group=g,rewards=z["rewards"].tolist())
    ends,snaps,before,*_=prefix(root/"train"/str(g),history=True)
    model=load_model(base,256)
    xyz=partial(initial_xyz,params=load_head(previous/"six_xyz.pt"))
    both_features,both_rewards,both_masks=[],[],[]
    for tick in ends:
        assert tick is not None and before[ends[0]-1,0]==0
        pre=first_event(before[ends[0]:tick])
        features=np.zeros((LAST,258),np.float32)
        valid=np.zeros(LAST,bool)
        if pre is not None:
            rewards=[int(pre[1])]*(LAST+1)
        else:
            states={}
            hidden=[]
            def observe(s,j,h,geom):
                if j<=LAST:
                    states[j]=fork(s)
                    if j<LAST:hidden.append(h[0])
                return geom
            def latest(j,u):
                if j<LAST:
                    features[j]=observation(hidden[j],u[3],j).numpy()
                    valid[j]=True
                return grip_command(u,j>=LAST)
            ok,actions,post=rollout(model,tick,snaps,xyz,6,geometry_probe=observe,action_transform=latest,recovery=until_event)
            assert score_episode(post)[1]==ok
            extended=snaps.copy()
            for j,s in states.items():
                if j:extended[tick+10*j]=(s,actions[j-1],True)
            rewards=[]
            for delay in range(LAST):
                prior=first_event(post[:10*delay])
                if prior is not None:
                    rewards.append(int(prior[1]))
                    continue
                assert valid[delay]
                ok_branch,_,outcome=rollout(model,tick+delay*10,extended,xyz,max(0,6-delay),
                                            action_transform=lambda j,u:grip_command(u,True),recovery=until_event)
                assert score_episode(outcome)[1]==ok_branch
                rewards.append(int(ok_branch))
            rewards.append(int(ok))
        both_features.append(features)
        both_masks.append(valid)
        both_rewards.append(rewards)
    save_npz(path,features=np.stack(both_features),valid=np.stack(both_masks),rewards=np.asarray(both_rewards))
    return dict(group=g,rewards=both_rewards)


def logits_for(x,head):
    normalized=((x-head["mean"])/head["scale"]).clamp(-5,5)
    return 1.5*x[...,-2]-1.5+normalized@head["weight"]+head["bias"]


def fit(rows,out):
    torch.set_num_threads(1)
    blocks={k:[] for k in ("features","valid","rewards")}
    for row in rows:
        with np.load(out/"branches"/f"{row['group']}.npz") as z:
            for key in blocks:blocks[key].extend(z[key])
    x=torch.from_numpy(np.stack(blocks["features"]))
    valid=torch.from_numpy(np.stack(blocks["valid"]))
    rewards=torch.from_numpy(np.stack(blocks["rewards"])).float()
    assert rewards.shape==(len(x),LAST+1) and ((rewards==0)|(rewards==1)).all()
    for flags,rs in zip(valid,rewards):
        n=int(flags.sum())
        assert flags[:n].all() and not flags[n:].any() and (rs[n:]==rs[n]).all()
    head=dict(mean=x[valid].mean(0),scale=x[valid].std(0,unbiased=False).clamp_min(.1),
              weight=torch.zeros(x.shape[-1],requires_grad=True),bias=torch.zeros((),requires_grad=True))
    opt=torch.optim.Adam([head["weight"],head["bias"]],lr=.01)
    history=[]
    for step in range(101):
        probs=close_probabilities(logits_for(x,head))
        # Constant rewards for a scenario carry exactly zero gradient.
        advantage=rewards-rewards[:,-1:]
        loss=-(probs*advantage).sum(1).mean()
        if step in (0,10,40,100):
            history.append(dict(step=step,expected_success=float((probs.detach()*rewards).sum(1).mean())))
            if step:torch.save({k:v.detach().clone() for k,v in head.items()},out/f"grip{step}.pt")
        if step<100:
            opt.zero_grad()
            loss.backward()
            opt.step()
    write(out/"training.json",dict(groups=[r["group"] for r in rows],conditions=len(x),schedule_scores=rewards.numel(),
        informative=int((rewards.max(1).values!=rewards.min(1).values).sum()),history=history))


def measure(job):
    split,root,base,previous,out,g,names=job
    ends,snaps,before,*_=prefix(root/"test"/str(g),history=True)
    model=load_model(base,256)
    xyz=partial(initial_xyz,params=load_head(previous/"six_xyz.pt"))
    result={}
    for mode,tick in zip(("immediate","delayed"),ends):
        assert tick is not None and before[ends[0]-1,0]==0
        pre=before[ends[0]:tick]
        result[mode]={}
        for name in names:
            pre_event=first_event(pre)
            if pre_event is None:
                h=None
                closed=False
                fixed=int(name.split("_")[1]) if name.startswith("fixed_") else None
                def observe(s,j,hidden,geom):
                    nonlocal h
                    h=hidden[0]
                    return geom
                def decide(j,u):
                    nonlocal closed
                    if fixed is not None:
                        return grip_command(u,j>=fixed)
                    if not closed:
                        closed=j>=LAST or logits_for(observation(h,u[3],j),head).item()>=0
                    return grip_command(u,closed)
                old=name=="previous"
                if not old and fixed is None:head=load_head(out/(name+".pt"))
                _,actions,post=rollout(model,tick,snaps,xyz,6,geometry_probe=None if old or fixed is not None else observe,
                    action_transform=None if old else decide,recovery=until_event)
                post=np.concatenate((pre,post))
            else:
                post=pre
                actions=np.empty((0,7))
            i,caught,truncated=score_episode(post)
            dest=out/"checks"/f"{split}_{g}_{mode}_{name}.npz"
            save_npz(dest,post=post[:i+1],actions=actions,trigger=tick,release=ends[0])
            with np.load(dest) as z:assert score_episode(z["post"])==(i,caught,truncated)
            result[mode][name]=dict(caught=int(caught),before=bool(pre_event and pre_event[1]),truncated=truncated)
    return dict(group=g,results=result)


def evaluate(split,root,base,previous,out,names,used):
    groups=[r["group"] for r in json.loads((root/"primary2000.json").read_text())]
    assert len(groups)==len(set(groups)) and used.isdisjoint(groups)
    used.update(groups)
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(measure,[(split,root,base,previous,out,g,names) for g in groups])
    write(out/(split+".json"),rows)
    results={}
    for name in names:
        results[name]={}
        for mode in ("immediate","delayed"):
            pairs=[(r["results"][mode]["previous"],r["results"][mode][name]) for r in rows]
            results[name][mode]=dict(n=len(rows),caught=sum(b["caught"] for _,b in pairs),before=sum(b["before"] for _,b in pairs),
                    gained=sum(b["caught"]>a["caught"] for a,b in pairs),lost=sum(b["caught"]<a["caught"] for a,b in pairs),
                    truncated=sum(b["truncated"] for _,b in pairs))
    print(split, {k:[m["caught"] for m in v.values()] for k,v in results.items()},flush=True)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("base","previous","out"):p.add_argument(k,type=Path)
    p.add_argument("--resume-test",action="store_true")
    a=p.parse_args()
    for sub in ("branches","checks"):(a.out/sub).mkdir(exist_ok=True,parents=True)
    root=a.previous/"train_scenes"
    groups=[r["group"] for r in json.loads((root/"collection.json").read_text()) if r["status"] in ("expert_missed","accepted")]
    files=[a.base/"w256.pt",a.previous/"six_xyz.pt"]
    def fingerprints():return [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    original=fingerprints()
    used=set(groups)|set(json.loads((a.previous/"training.json").read_text())["groups"])
    if a.resume_test:
        locked=json.loads((a.out/"locked.json").read_text())
        best,selected,val=locked["proposal"],locked["selected"],locked["validation"]
        used.update(r["group"] for r in json.loads((a.out/"validation.json").read_text()))
    else:
        with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
            rows=pool.map(train_scene,[(root,a.base,a.previous,a.out,g) for g in groups])
        fit(rows,a.out)
        names=["previous","grip10","grip40","grip100"]
        val=evaluate("validation",a.previous/"test_scenes",a.base,a.previous,a.out,names,used)
        def count(k):return sum(m["caught"] for m in val[k].values())
        best=max(names[1:],key=count)
        selected=max(names,key=count)
        write(a.out/"locked.json",dict(proposal=best,selected=selected,validation=val))
    result=evaluate("independent",a.out/"fresh",a.base,a.previous,a.out,["previous",best],used)
    assert original==fingerprints()
    write(a.out/"summary.json",dict(selected=selected,proposal=best,base_sha256=original[0],translation_sha256=original[1],
                                     validation=val,independent=result))
