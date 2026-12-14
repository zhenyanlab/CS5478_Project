"""Train a short translation correction using only the final airborne grasp reward."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import mp, prefix, save_npz, st, write
from fit_initial_translation import apply_weights, features, load_head
from relational61 import load_model
from train_binary_grasp import score_episode, until_event
from train_contact_policy import rollout

OFFSETS=np.vstack((np.zeros(3),.8*np.eye(3),-.8*np.eye(3),
                   [[x,y,0.] for x in (-.6,.6) for y in (-.6,.6)])).astype(np.float32)
BRAKE=len(OFFSETS)
OPTIONS=BRAKE+1


def closed_translation(command,step,choice):
    result=command.copy()
    result[3]=1.
    if step<3:
        if choice==BRAKE:
            result[:3]=0.
        else:
            result[:3]=np.clip(result[:3]+OFFSETS[choice],-1,1)
    return result


def select(x,head):
    norm=((x-head["mean"])/head["scale"]).clamp(-5,5)
    return norm@head["weights"]+head["bias"]


def run_episode(model,initial,tick,snaps,option,selector=None):
    state=[]
    chosen=option
    def xyz(model,images,robot,plan):
        nonlocal chosen
        x=features(model,images,robot)
        if not state:
            state.append(x[0].numpy().copy())
            if selector is not None:
                chosen=int(select(x,selector).argmax(1).item())
        return apply_weights(x,plan[:,0,:3],initial)
    def act(j,u):
        return closed_translation(u,j,chosen)
    ok,actions,post=rollout(model,tick,snaps,xyz,6,action_transform=act,recovery=until_event)
    i,caught,truncated=score_episode(post)
    assert ok==caught and (actions[:,6]==1).all()
    return state[0],chosen,actions,post[:i+1],int(caught),truncated


def collect(job):
    folder,base,previous,out,g=job
    path=out/"branches"/f"{g}.npz"
    if path.exists():
        with np.load(path) as z:return dict(group=g,rewards=z["rewards"].tolist())
    ends,snaps,obs,*_=prefix(folder/"train"/str(g),history=True)
    tick=ends[0]
    assert tick is not None and not obs[tick-1,:2].any()
    model=load_model(base,256)
    initial=load_head(previous/"six_xyz.pt")
    rewards=[];timeouts=[]
    for k in range(OPTIONS):
        feat,_,_,_,caught,limited=run_episode(model,initial,tick,snaps,k)
        if not k:reference=feat
        rewards.append(caught)
        timeouts.append(limited)
    save_npz(path,x=reference,rewards=np.array(rewards),truncated=np.array(timeouts))
    return dict(group=g,rewards=rewards)


def manifest(previous,archive,out):
    path=out/"train_manifest.json"
    if path.exists():return json.loads(path.read_text())
    recent=previous/"train_scenes"
    main=[r["group"] for r in json.loads((recent/"collection.json").read_text()) if r["status"] in ("expert_missed","accepted")]
    eligible=[int(f.parent.name) for f in (archive/"train").glob("8*/0.npz")
              if (f.parent/"natural_outcome.json").is_file()]
    old=set(json.loads((previous/"training.json").read_text())["groups"])
    sampled=np.random.default_rng(76279).choice(sorted(set(eligible)-old-set(main)),128,replace=False)
    rows=[dict(root=str(recent),group=g) for g in main]+[dict(root=str(archive),group=int(g)) for g in sampled]
    assert len(rows)==len({r["group"] for r in rows})
    write(path,rows)
    return rows


def terminal_loss(logits,rewards):
    # Subtracting the baseline policy's outcome only centers the gradient.
    return -(logits.softmax(1)*(rewards-rewards[:,:1])).sum(1).mean()


def fit(rows,out):
    torch.set_num_threads(1)
    feats=[]
    truncated=0
    for r in rows:
        with np.load(out/"branches"/f"{r['group']}.npz") as z:
            feats.append(z["x"])
            truncated+=int(z["truncated"].sum())
    x=torch.tensor(np.stack(feats))
    r=torch.tensor([v["rewards"] for v in rows],dtype=torch.float32)
    chunks=x.split([256,54,x.shape[1]-310],dim=1)
    scale=torch.cat([v.std(0,unbiased=False).clamp_min(floor)*(v.shape[1]**.5)
                     for v,floor in zip(chunks,(.05,.1,.01))])
    h=dict(mean=x.mean(0),scale=scale,weights=torch.zeros(x.shape[1],OPTIONS,requires_grad=True),
           bias=torch.zeros(OPTIONS,requires_grad=True))
    optimizer=torch.optim.Adam([h["weights"],h["bias"]],lr=.015)
    history=[]
    for step in range(121):
        logits=select(x,h)
        loss=terminal_loss(logits,r)
        if step in (0,5,25,60,120):
            if step:torch.save({k:v.detach().clone() for k,v in h.items()},out/f"net{step}.pt")
            history.append(dict(step=step,caught=int(r.gather(1,logits.argmax(1,keepdim=True)).sum()),loss=loss.item()))
        if step<120:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    totals=r.sum(0).tolist()
    info=dict(training_groups=len(rows),rollouts=r.numel(),informative=int((r.max(1).values!=r.min(1).values).sum()),
              timeout=truncated,constant_scores=totals,fixed=int(np.argmax(totals)),history=history)
    write(out/"training.json",info)
    return info


def measure(job):
    root,base,previous,out,split,g,options=job
    ends,snaps,obs,*_=prefix(root/"test"/str(g),history=True)
    tick=ends[0]
    assert tick is not None and not obs[tick-1,:2].any()
    model=load_model(base,256)
    initial=load_head(previous/"six_xyz.pt")
    results={}
    for label,k in options.items():
        selector=load_head(out/(label+".pt")) if k is None else None
        _,which,actions,post,hit,truncated=run_episode(model,initial,tick,snaps,k,selector)
        path=out/"checks"/f"{split}_{g}_{label}.npz"
        save_npz(path,post=post,actions=actions,choice=which,trigger=tick,release=tick)
        with np.load(path) as z:
            assert score_episode(z["post"])==(len(post)-1,bool(hit),truncated) and (z["actions"][:,6]==1).all()
        results[label]=dict(caught=hit,choice=which,truncated=truncated)
    return dict(group=g,results=results)


def evaluate(root,base,previous,out,split,options,used):
    groups=[r["group"] for r in json.loads((root/"primary2000.json").read_text())]
    assert len(set(groups))==len(groups) and used.isdisjoint(groups)
    used.update(groups)
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(measure,[(root,base,previous,out,split,g,options) for g in groups])
    write(out/(split+".json"),rows)
    summary={}
    for name in options:
        pairs=[(r["results"]["previous"]["caught"],r["results"][name]["caught"]) for r in rows]
        summary[name]=dict(total=len(rows),caught=sum(b for a,b in pairs),
                           gained=sum(b>a for a,b in pairs),lost=sum(b<a for a,b in pairs),
                           truncated=sum(r["results"][name]["truncated"] for r in rows))
    print(split,summary,flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("archive","base","previous","validation","out"):p.add_argument(key,type=Path)
    p.add_argument("--stage",choices=("train","test"),required=True)
    a=p.parse_args()
    for sub in ("branches","checks"):(a.out/sub).mkdir(parents=True,exist_ok=True)
    rows=manifest(a.previous,a.archive,a.out)
    used={r["group"] for r in rows}|set(json.loads((a.previous/"training.json").read_text())["groups"])
    if a.stage=="train":
        with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
            observed=list(pool.imap_unordered(collect,[(Path(r["root"]),a.base,a.previous,a.out,r["group"]) for r in rows]))
        info=fit(sorted(observed,key=lambda r:r["group"]),a.out)
        options=dict(previous=0)
        if info["fixed"]:options["constant"]=info["fixed"]
        options.update({f"net{s}":None for s in (5,25,60,120)})
        val=evaluate(a.validation,a.base,a.previous,a.out,"validation",options,used)
        best=max((k for k in options if k.startswith("net")),key=lambda k:val[k]["caught"])
        selected=max(options,key=lambda k:val[k]["caught"])
        write(a.out/"locked.json",dict(proposal=best,selected=selected,options=options,validation=val))
    else:
        lock=json.loads((a.out/"locked.json").read_text())
        used.update(r["group"] for r in json.loads((a.out/"validation.json").read_text()))
        final={k:lock["options"][k] for k in dict.fromkeys(["previous",lock["selected"],lock["proposal"]])}
        if "constant" in lock["options"]:final["constant"]=lock["options"]["constant"]
        summary=evaluate(a.out/"fresh",a.base,a.previous,a.out,"independent",final,used)
        write(a.out/"summary.json",dict(selected=lock["selected"],proposal=lock["proposal"],independent=summary))
