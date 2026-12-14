"""Learn a single observation-to-action policy for every tick of airborne recovery."""
import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from contact_trigger_expert import mp, st, write
from evaluate_timed_intercept import run_case
from paired_random_releases import read
from run_visual_intercept import load_reader


def features(marks, pred, history, tick):
    robot = history[-1]
    # Image coordinates and their most recent changes keep the direction of motion.
    xy = marks.reshape(8, 2, 4)[:, :, :2]
    return torch.cat((pred, robot[-6:], robot[[2,3,10,11,12,13]], robot[27:34],
                      marks[-1], (xy[-1]-xy[-3]).flatten(), pred.new_tensor([min(tick,20)/10])))


def network(n):
    return nn.Sequential(nn.Linear(n,64), nn.SiLU(), nn.Linear(64,32), nn.SiLU(), nn.Linear(32,5))


def loss(pred, actions, pursue):
    xyz = F.smooth_l1_loss(pred[:,:3].tanh(), actions[:,:3], reduction="none").mean(-1)
    grip = F.binary_cross_entropy_with_logits(pred[:,3], (actions[:,3]+1)/2, reduction="none")
    select = F.binary_cross_entropy_with_logits(pred[:,4], pursue, reduction="none")
    return xyz*pursue + grip + select


def targets(kind, label, j):
    # Both alternatives succeeded from identical inputs in these scenes. Use
    # the closed branch for that decision, and keep the diverged retry history.
    if kind=="retry" and label=="both" and j<=1:
        return None
    return float(kind=="retry" and j>0)


@torch.no_grad()
def dataset(out, paired=None):
    if paired is None:
        paired=out.parent/"paired_decisions84"
    reader=load_reader(out.parent/"visual_intercept81")
    values=[]; actions=[]; pursuits=[]; groups=[]
    rows=read(paired/"manifest.json")["rows"]
    trajectories=0
    for r in rows:
        for kind in ("hold","retry"):
            if not r.get(kind+"_caught"):continue
            with np.load(paired/"demonstrations"/f"{r['group']}_{kind}.npz") as z:
                rgb=torch.from_numpy(z["frames"])
                marks=reader.marks(rgb)
                state=torch.from_numpy(z["robot"])
                ids=z["indices"]
                act=z["actions"]
                trajectories+=1
                for j,ix in enumerate(ids):
                    target=targets(kind,r["label"],j)
                    if target is None:
                        continue
                    m=marks[ix]
                    pred=reader.predict(reader.vector(m[None],state[j:j+1],torch.tensor([j])))[0]
                    values.append(features(m,pred,state[j],j)); actions.append(act[j,[0,1,2,6]])
                    groups.append(r["group"]); pursuits.append(target)
    return (torch.stack(values),torch.tensor(np.stack(actions)).float(),
            torch.tensor(pursuits),np.asarray(groups),trajectories)


def optimize(x,y,t,groups,train,valid,epochs):
    torch.manual_seed(86113)
    mean=x[train].mean(0);scale=x[train].std(0).clamp_min(.05)
    v=((x-mean)/scale).clamp(-6,6)
    model=network(x.shape[1]); opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    train_groups,counts=np.unique(groups[train],return_counts=True)
    by_group=dict(zip(train_groups,counts))
    weights=torch.tensor([1/by_group[g] for g in groups[train]],dtype=x.dtype)
    weights/=weights.sum()
    best=float("inf");best_epoch=0; curve=[]
    for epoch in range(1,epochs+1):
        prediction=model(v[train]);objective=(weights*loss(prediction,y[train],t[train])).sum()
        opt.zero_grad();objective.backward();opt.step()
        if epoch%5==0 or epoch==epochs:
            with torch.no_grad():
                if valid.any():
                    e=loss(model(v[valid]),y[valid],t[valid]).numpy()
                    metric=float(np.mean([e[groups[valid]==g].mean() for g in np.unique(groups[valid])]))
                else:
                    metric=float(objective.detach())
            curve.append(dict(epoch=epoch,train=float(objective.detach()),validation=metric if valid.any() else None))
            if metric<best:
                best=metric;best_epoch=epoch
    return dict(mean=mean,scale=scale,state=model.state_dict()),best_epoch,curve


def fit(out, extra=None):
    source=out.parent/"paired_decisions84"
    x,y,t,groups,n=dataset(out,source)
    ids=np.unique(groups)
    valid_ids=np.random.default_rng(86341).permutation(ids)[:13]
    sources=[source]
    if extra is not None:
        old_groups=set(read(source/"scenes.json")["groups"])
        if not old_groups.isdisjoint(read(extra/"scenes.json")["groups"]):
            raise ValueError("Training batches contain overlapping scenes")
        xx,yy,tt,gg,nn=dataset(out,extra)
        x,y,t=[torch.cat(pair) for pair in ((x,xx),(y,yy),(t,tt))]
        extra_ids=np.unique(gg)
        new_valid=np.random.default_rng(87341).permutation(extra_ids)[:max(1,len(extra_ids)//5)]
        valid_ids=np.r_[valid_ids,new_valid]
        groups=np.r_[groups,gg];n+=nn;ids=np.unique(groups)
        sources.append(extra)
    valid=np.isin(groups,valid_ids)
    _,epochs,curve=optimize(x,y,t,groups,~valid,valid,200)
    params,_,final=optimize(x,y,t,groups,np.ones(len(groups),bool),np.zeros(len(groups),bool),epochs)
    file=out/"policy.pt";torch.save(params,file)
    write(out/"fit.json",dict(groups=ids.tolist(),validation_ids=valid_ids.tolist(),trajectories=n,
          sources=[p.name for p in sources],
          action_windows=len(x),epochs=epochs,input_dim=x.shape[1],curve=curve,final=final,
          sha256=hashlib.sha256(file.read_bytes()).hexdigest()))


@lru_cache(2)
def weights(out):
    p=torch.load(out/"policy.pt",weights_only=True,map_location="cpu")
    model=network(len(p["mean"]));model.load_state_dict(p["state"])
    return model.eval(),p


def apply_action(y,baseline):
    action=baseline.copy()
    if y[4]>=0:
        action[:3]=np.tanh(y[:3])
    action[6]=1. if y[3]>=0 else -1.
    return action


def compare(job):
    out,root,g,split,previous=job
    def controller_for(directory):
        net,p=weights(directory)
        def controller(mode,marks,pred,robot,j,baseline):
            if mode=="continuous_settled":return baseline
            x=features(marks,torch.from_numpy(pred),robot[0],j)
            y=net(((x-p["mean"])/p["scale"]).clamp(-6,6)).numpy()
            return apply_action(y,baseline)
        return controller
    row=run_case((out,root,g,["continuous_settled","learned_unified"]),split=split,learned_control=controller_for(out))
    if previous is not None:
        old=run_case((out,root,g,["learned_unified"]),split=split,
                     learned_control=controller_for(previous),checks_dir=out/"previous_checks")
        row["results"]["previous_learned"]=old["results"]["learned_unified"]
    return row


def evaluate(out,stage,previous=None):
    (out/"checks").mkdir(parents=True,exist_ok=True)
    if previous is not None:
        (out/"previous_checks").mkdir(exist_ok=True)
    if stage=="fresh":
        root=out/"fresh";split="test"
        groups=[r["group"] for r in read(root/"primary2000.json")]
        assert len(groups)==len(set(groups))==64
        training=set(read(out/"fit.json")["groups"])
        for source in read(out/"fit.json").get("sources",["paired_decisions84"]):
            training.update(read(out.parent/source/"scenes.json")["groups"])
        if previous is not None:
            training.update(r["group"] for r in read(previous/"fresh"/"primary2000.json"))
            training.update(read(previous/"fit.json")["groups"])
        training.update(r["group"] for r in read(out.parent/"visual_intercept81"/"training_manifest.json"))
        assert training.isdisjoint(groups)
    else:
        root=Path(read(out.parent/"paired_decisions84"/"scenes.json")["source"]);split="train"
        groups=[r["group"] for r in read(out/"diagnosis.json")]
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(compare,[(out,root,g,split,previous) for g in groups])
    write(out/(stage+"_rows.json"),rows)
    report={}
    for mode in rows[0]["results"]:
        ms=[r["results"][mode] for r in rows]
        report[mode]=dict(scenes=len(ms),caught=sum(r["caught"] for r in ms),
                          reopened_caught=sum(r["verified_retry"] for r in ms))
    pairs=[(r["results"]["continuous_settled"]["caught"],r["results"]["learned_unified"]["caught"]) for r in rows]
    report.update(gained=sum(b and not a for a,b in pairs),lost=sum(a and not b for a,b in pairs))
    if previous is not None:
        report["previous_sha256"]=hashlib.sha256((previous/"policy.pt").read_bytes()).hexdigest()
    write(out/(stage+"_summary.json"),report);print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path);parser.add_argument("stage",choices=["fit","diagnostic","fresh"])
    parser.add_argument("--extra",type=Path)
    parser.add_argument("--previous",type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    if args.stage=="fit":fit(args.out,args.extra)
    else:evaluate(args.out,args.stage,args.previous)
