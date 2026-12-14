"""Fine-tune the six-step translation head against sampled physical approach costs."""
import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from collect_approach_outcomes import collect
from contact_trigger_expert import mp, st, write
from fit_initial_translation import apply_weights, load_head
from summarize_pursuit_feedback import summarize, verify_trace
from train_pursuit_feedback import evaluate_scene


def measured_cost(gaps, grounded):
    return .35*gaps[...,0]+.65*gaps[...,1]+300*grounded


def multiplicity(choices):
    return (choices[:,:,None,:]==choices[:,None,:,:]).all(-1).sum(-1)


def expected_cost(command, choices, costs, repeats):
    squared=(choices-command[:,None,:]).square().sum(-1)
    probabilities=torch.softmax(-squared/(2*.32**2)-repeats.log(), dim=1)
    return (probabilities*(costs-costs[:,:1])).sum(1)


def train(previous,out):
    torch.set_num_threads(1)
    groups=[r["group"] for r in json.loads((out/"collection.json").read_text())]
    seen=set(json.loads((previous/"training.json").read_text())["groups"])
    held=sorted(map(int,np.random.default_rng(73055).choice(sorted(set(groups)-seen),12,replace=False)))
    data={k:[] for k in ("x","base","choices","gaps","ground","protected")}
    mask=[]
    for g in groups:
        with np.load(out/"branches"/f"{g}.npz") as archive:
            for key in data:data[key].append(archive[key])
            mask.extend([g in held]*len(archive["x"]))
    x,base,choices,gaps,ground,protected=(torch.tensor(np.concatenate(v),dtype=torch.float32) for v in data.values())
    valid=torch.tensor(mask)
    controls=choices[:,0]
    costs=measured_cost(gaps,ground)
    repeats=multiplicity(choices).float()
    head={k:v.detach().clone() for k,v in load_head(previous/"six_xyz.pt").items()}
    torch.testing.assert_close(apply_weights(x,base,head),controls,atol=1e-5,rtol=0)
    opt=torch.optim.Adam([head[k].requires_grad_() for k in ("weights","bias")],lr=.01)
    def objective():
        cmd=apply_weights(x,base,head)
        change=(cmd-controls).square().sum(1)
        approach=expected_cost(cmd,choices,costs,repeats)
        return (1-protected)*approach+(3+40*protected)*change
    history=[]
    best=float("inf")
    for step in range(151):
        scores=objective()
        if step in (0,5,10,20,40,80,150):
            val=scores[valid].mean().item()
            history.append(dict(step=step,training=scores[~valid].mean().item(),validation=val))
            if val<best:
                best,chosen=val,step
                torch.save({k:v.detach().clone() for k,v in head.items()},out/"six_xyz.pt")
        if step==150:break
        opt.zero_grad()
        scores[~valid].mean().backward()
        opt.step()
    info=dict(training_groups=sorted(set(groups)-set(held)),validation_groups=held,training_states=int((~valid).sum()),
              validation_states=int(valid.sum()), protected_states=int(protected.sum()),selected_update=chosen,
              cost_history=history, sampled_branches=int(choices.shape[0]*choices.shape[1]))
    write(out/"training.json",info)
    return held


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("base","previous","out"):p.add_argument(key,type=Path)
    a=p.parse_args()
    held=train(a.previous,a.out)
    digest=hashlib.sha256((a.out/"six_xyz.pt").read_bytes()).hexdigest()
    train_scenes=a.previous/"train_scenes"
    (a.out/"validation").mkdir(exist_ok=True)
    jobs=[(train_scenes,a.base,a.previous,a.out,g) for g in held]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        pool.map(partial(collect,candidate=a.out/"six_xyz.pt"),jobs)
    gaps=[]
    hazards=[]
    for g in held:
        with np.load(a.out/"validation"/f"{g}.npz") as z:
            gaps.extend(z["gaps"]);hazards.extend(z["ground"])
    gaps=np.stack(gaps);hazards=np.stack(hazards)
    delta=measured_cost(gaps,hazards)[:,1]-measured_cost(gaps,hazards)[:,0]
    common=~hazards.any(1)
    summary=dict(weights_sha256=digest,validation=dict(n=len(delta),paired_mean_change_mm=float(delta.mean()),
                 airborne_n=int(common.sum()),paired_40ms_median_change_mm=float(np.median((gaps[:,1,1]-gaps[:,0,1])[common]))))
    used={r["group"] for r in json.loads((a.out/"collection.json").read_text())}
    used.update(json.loads((a.previous/"training.json").read_text())["groups"])
    (a.out/"traces").mkdir(exist_ok=True)
    for split,scenes,expected in (("previous32",a.previous/"test_scenes",32),("fresh48",a.out/"fresh",48)):
        groups=[r["group"] for r in json.loads((scenes/"primary2000.json").read_text())]
        assert len(groups)==len(set(groups))==expected and used.isdisjoint(groups)
        used.update(groups)
        jobs=[(scenes,a.base,a.previous,a.out,g,None) for g in groups]
        with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
            rows=pool.map(partial(evaluate_scene,compare_six=True),jobs)
        for r in rows:
            for mode,pair in r["results"].items():
                for k,result in pair.items():
                    if result["triggered"]:
                        verify_trace(a.out/"traces"/f"{r['group']}_{mode}_{k}.npz",result["caught"],r["passive_fell"])
        write(a.out/(split+".json"),rows)
        summary[split]={mode:summarize([r["results"][mode] for r in rows]) for mode in ("immediate","delayed")}
        assert hashlib.sha256((a.out/"six_xyz.pt").read_bytes()).hexdigest()==digest
        write(a.out/"summary.json",summary)
        print(split,[summary[split][m]["caught"] for m in ("immediate","delayed")],flush=True)
