"""Learn the translation readout from paired, binary terminal grasp rewards."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import mp, prefix, save_npz, st, write
from fit_initial_translation import apply_weights, features, initial_xyz, load_head
from relational61 import load_model
from train_binary_grasp import adjust, first_event, score_episode, until_event
from train_contact_policy import rollout

SIGMA=.32


def advantages(rewards):
    r=np.asarray(rewards,dtype=np.float32)
    return (r-r.mean())*len(r)/(len(r)-1)


def experiment(job):
    base,previous,out,folder,group=job
    cache=out/"exploration"/f"{group}.npz"
    if cache.is_file():
        with np.load(cache) as z:
            return dict(group=group,rewards=z["rewards"].tolist(),truncated=int(z["truncated"]) if "truncated" in z else 0)
    ends,snaps,before,*_=prefix(folder/"train"/str(group),history=True)
    model=load_model(base,256)
    head=load_head(previous/"six_xyz.pt")
    entries=[]
    outcomes=[]
    truncated=0
    for mode,tick in enumerate(ends):
        assert tick is not None and before[ends[0]-1,0]==0
        pre=first_event(before[ends[0]:tick])
        samples=[]
        rewards=[]
        for draw in range(4):
            recorded=[]
            noise=np.random.default_rng([74119,group,mode,draw]).normal(0,SIGMA,(6,3)).astype(np.float32)
            def explore(model,images,robot,plan):
                x=features(model,images,robot)
                mu=apply_weights(x,plan[:,0,:3],head)
                a=mu+torch.from_numpy(noise[len(recorded)][None])
                recorded.append((x[0].numpy().copy(),plan[0,0,:3].numpy().copy(),a[0].numpy().copy()))
                return a
            if pre is None:
                ok,actions,post=rollout(model,tick,snaps,explore,6,recovery=until_event)
                first=score_episode(post)
                assert ok==first[1]
                truncated+=int(first[2])
                # Only commands up to the success/landing event are causally eligible.
                assert len(recorded)==min(6,first[0]//10+1)
            else:
                ok=pre[1]
            rewards.append(int(ok))
            samples.append(recorded)
        outcomes.append(rewards)
        for a,trial in zip(advantages(rewards),samples):
            for x,base_command,sampled in trial:
                entries.append((x,base_command,sampled,a))
    assert entries
    xs,plans,actions,adv=map(np.stack,zip(*entries))
    save_npz(cache,x=xs,plans=plans,actions=actions,adv=adv,rewards=outcomes,truncated=truncated)
    return dict(group=group,rewards=outcomes,truncated=truncated)


def fit(exploration,previous,out):
    torch.set_num_threads(1)
    data=[[] for _ in range(4)]
    for row in exploration:
        with np.load(out/"exploration"/f"{row['group']}.npz") as z:
            for seq,k in zip(data,("x","plans","actions","adv")):seq.append(z[k])
    x,b,sampled,adv=(torch.from_numpy(np.concatenate(col)) for col in data)
    head={k:t.detach().clone() for k,t in load_head(previous/"six_xyz.pt").items()}
    head["weights"].requires_grad_()
    head["bias"].requires_grad_()
    mu=apply_weights(x,b,head)
    log_prob=-.5*((sampled-mu)/SIGMA).square().sum(1)
    num_rollouts=8*len(exploration)
    loss=-(adv*log_prob).sum()/num_rollouts
    loss.backward()
    with torch.no_grad():
        # Scale the one policy-gradient update; model selection uses only binary rewards.
        normalized=((x-head["mean"])/head["scale"]).clamp(-5,5)
        shift=normalized@head["weights"].grad+head["bias"].grad
        rms=float(shift.square().mean().sqrt())
        for label,target in (("small",.05),("large",.15)):
            new={k:t.detach().clone() for k,t in head.items()}
            for k in ("weights","bias"):
                new[k]-=target/max(rms,1.e-8)*head[k].grad
            torch.save(new,out/(label+".pt"))
    rewards=np.array([r["rewards"] for r in exploration])
    write(out/"gradient.json",dict(scenes=len(exploration),trials=num_rollouts,caught=int(rewards.sum()),
                                  informative_pairs=int((np.ptp(rewards,axis=2)>0).sum()),
                                  rms_gradient=rms,observed_actions=len(x)))


def evaluate(job):
    split,folder,g,base,policies,out=job
    ends,snaps,before,*_=prefix(folder/"test"/str(g),history=True)
    model=load_model(base,256)
    results={}
    for mode,tick in zip(("immediate","delayed"),ends):
        assert tick is not None and before[ends[0]-1,0]==0
        pre=before[ends[0]:tick]
        results[mode]={}
        for name,(path,scale,threshold) in policies.items():
            existing=first_event(pre)
            if existing is None:
                update=partial(initial_xyz,params=load_head(path))
                settings=partial(adjust,scale=scale,threshold=threshold) if (scale,threshold)!=(1.,0.) else None
                _,actions,post=rollout(model,tick,snaps,update,6,action_transform=settings,recovery=until_event)
                post=np.concatenate((pre,post))
            else:
                actions=np.empty((0,7))
                post=pre
            idx,reward,truncated=score_episode(post)
            path=out/"checks"/f"{split}_{g}_{mode}_{name}.npz"
            save_npz(path,post=post[:idx+1],actions=actions,trigger=tick,release=ends[0])
            with np.load(path) as z:assert score_episode(z["post"])==(idx,reward,truncated)
            results[mode][name]=int(reward)
    return dict(group=g,results=results)


def check(split,folder,base,policies,out,used):
    groups=[r["group"] for r in json.loads((folder/"primary2000.json").read_text())]
    assert len(groups)==len(set(groups)) and used.isdisjoint(groups)
    used.update(groups)
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(evaluate,[(split,folder,g,base,policies,out) for g in groups])
    write(out/(split+".json"),rows)
    counts={name:{mode:sum(r["results"][mode][name] for r in rows) for mode in ("immediate","delayed")} for name in policies}
    print(split,counts,flush=True)
    return counts


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("base","previous","fresh","out"):p.add_argument(key,type=Path)
    a=p.parse_args()
    for k in ("exploration","checks"):(a.out/k).mkdir(exist_ok=True,parents=True)
    scenes=a.previous/"train_scenes"
    groups=[r["group"] for r in json.loads((scenes/"collection.json").read_text()) if r["status"] in ("expert_missed","accepted")]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        explored=pool.map(experiment,[(a.base,a.previous,a.out,scenes,g) for g in groups])
    write(a.out/"exploration.json",explored)
    fit(explored,a.previous,a.out)
    base=(a.previous/"six_xyz.pt",1.,0.)
    variants={"previous":base,"small":(a.out/"small.pt",1.,0.),"large":(a.out/"large.pt",1.,0.)}
    grid=json.loads((a.out.parent/"binary74/selection.json").read_text())
    if grid["selected"]:
        variants["settings"]=(base[0],grid["scale"],grid["threshold"])
    used=set(groups)|set(json.loads((a.previous/"training.json").read_text())["groups"])
    validation=check("validation",a.previous/"test_scenes",a.base,variants,a.out,used)
    choice=max(variants,key=lambda k:sum(validation[k].values()))
    # Also report the best learned head even if the incumbent wins a validation tie.
    proposal=max(("small","large"),key=lambda k:sum(validation[k].values()))
    final={k:variants[k] for k in dict.fromkeys(("previous",proposal,choice))}
    write(a.out/"locked.json",dict(selected=choice,learned_proposal=proposal,validation=validation))
    counts=check("independent",a.fresh,a.base,final,a.out,used)
    write(a.out/"summary.json",dict(selected=choice,learned_proposal=proposal,validation=validation,independent=counts))

