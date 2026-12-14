"""Fit a causal pursuit and gripper policy using only verified demonstration windows."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from learn_intercept_vision import MotionReader
from pack_position_data import read,write,digest


def split(rows,seed=931214):
    assert len({r["group"] for r in rows})==len(rows)
    assert all(r["success"] and r["free_ms"]>=20 and r["max_gap_mm"]>=1 for r in rows)
    rng=np.random.default_rng(seed)
    # Test and validation run on the same machine that generated their exact states.
    val=[];test=[]
    for b in range(24):
        eligible=sorted(r["group"] for r in rows if r["bucket"]==b and r["shard"].startswith("remote_"))
        sample=rng.choice(eligible,16,replace=False).tolist()
        val+=sample[:6]
        test+=sample[6:]
    train=sorted({r["group"] for r in rows}-set(val+test))
    return dict(train=train,validation=val,test=test)


def encode(reader,marks,robot,tick,*,include_motion=True):
    raw=reader.vector(marks,robot,tick)
    # Use recent motion and tactile history plus all eight image observations.
    chosen=robot[:,[-4,-3,-2,-1]]
    state=torch.cat([chosen[:,:,[2,3,10,11,12,13]],chosen[:,:,27:30],
                     chosen[:,:,33:34],chosen[:,:,-6:]],dim=2)
    xy=marks.reshape(-1,8,2,4)[:,:,:,:2]
    recent=xy[:,-4:]-xy[:,-5:-1]
    inputs=[raw,reader.predict(raw)] if include_motion else [raw]
    return torch.cat([*inputs,state.flatten(1),recent.flatten(1)],dim=1)


def policy(dim):
    return nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.1),
                         nn.Linear(256,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,4))


def objective(output,target):
    xyz=F.smooth_l1_loss(output[:,:3].tanh(),target[:,:3],beta=.35,reduction="none").mean(1)
    grip=F.binary_cross_entropy_with_logits(output[:,3],(target[:,3]+1)/2,reduction="none")
    return xyz*2+grip


@torch.no_grad()
def cache(dest,out):
    rows=read(dest/"strict_training.json")
    ids=split(rows)
    assert len(ids["train"])==10010
    write(out/"split.json",ids)
    reserved=set(ids["test"])
    reader=MotionReader()
    path=out.parent/"joint_policy88"/"frozen"/"motion.pt"
    assert digest(path)==read(path.parent.parent/"fit.json")["frozen"]["reader"]
    reader.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    torch.save(reader.state_dict(),out/"reader.pt")
    reader.cuda().eval()
    features=[];actions=[];groups=[];ticks=[]
    files=sorted({r["shard"] for r in rows})
    for name in files:
        selected=[r for r in rows if r["shard"]==name and r["group"] not in reserved]
        with ZipFile(dest/name) as z:
            for j in range(0,len(selected),32):
                rgb=[];idx=[];obs=[];target=[];group=[];tick=[];offset=0
                for r in selected[j:j+32]:
                    with np.load(BytesIO(z.read(f"demos/{r['group']}.npz"))) as d:
                        im=d["frames"]
                        rgb.append(im);idx.append(d["indices"]+offset)
                        obs.append(d["robot"]);target.append(d["actions"][:,[0,1,2,6]])
                        n=len(target[-1])
                        group.extend([r["group"]]*n);tick.extend(range(n));offset+=len(im)
                images=torch.from_numpy(np.concatenate(rgb)).cuda()
                marks=torch.cat([reader.marks(b) for b in images.split(128)])
                robot=torch.from_numpy(np.concatenate(obs)).cuda()
                ix=torch.from_numpy(np.concatenate(idx)).cuda()
                vectors=encode(reader,marks[ix],robot,torch.tensor(tick,device="cuda"))
                features.append(vectors.cpu())
                actions.append(torch.from_numpy(np.concatenate(target)).float())
                groups.extend(group);ticks.extend(tick)
        print(name,len(groups),flush=True)
    assert set(groups)==set(ids["train"]+ids["validation"])
    dataset=dict(x=torch.cat(features),y=torch.cat(actions),groups=torch.tensor(groups),ticks=torch.tensor(ticks))
    assert all(torch.isfinite(a).all() for a in dataset.values())
    torch.save(dataset,out/"cache.pt")


def fit(out):
    torch.manual_seed(931214)
    d=torch.load(out/"cache.pt",map_location="cuda",weights_only=True)
    ids=read(out/"split.json")
    x,y,gs=d["x"],d["y"],d["groups"]
    train=torch.isin(gs,torch.tensor(ids["train"],device="cuda"))
    valid=torch.isin(gs,torch.tensor(ids["validation"],device="cuda"))
    assert (train^valid).all()
    mean=x[train].mean(0);std=x[train].std(0).clamp_min(.01)
    x=((x-mean)/std).clamp(-6,6)
    model=policy(x.size(1)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=48,eta_min=5.e-5)
    idx=torch.where(train)[0]
    _,inverse,count=gs.unique(return_inverse=True,return_counts=True)
    w=1/count[inverse].float()
    w=w/w[train].mean()
    best=float("inf");history=[]
    for epoch in range(1,49):
        model.train()
        for batch in idx[torch.randperm(len(idx),device=x.device)].split(512):
            loss=(objective(model(x[batch]),y[batch])*w[batch]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        lr.step()
        with torch.no_grad():
            model.eval()
            pred=model(x)
            err=objective(pred,y)
            score=float((w[valid]*err[valid]).sum()/w[valid].sum())
            record=dict(epoch=epoch,train=float((err[train]*w[train]).mean()),validation=score,
                        grip_accuracy=float(((pred[valid,3]>0)==(y[valid,3]>0)).float().mean()),
                        xyz_mae=float((pred[valid,:3].tanh()-y[valid,:3]).abs().mean()))
            history.append(record)
            if score<best:
                best=score;chosen=epoch
                torch.save(dict(mean=mean.cpu(),std=std.cpu(),weights={k:v.cpu() for k,v in model.state_dict().items()}),
                           out/"policy.pt")
            if epoch%8==0 or epoch==1:
                print(record,flush=True)
    report=dict(split={k:len(v) for k,v in ids.items()},train_windows=int(train.sum()),
                validation_windows=int(valid.sum()),input_dim=x.size(1),chosen=chosen,history=history,
                sha256=digest(out/"policy.pt"),reader_sha256=digest(out/"reader.pt"))
    write(out/"fit.json",report)
    print("selected",history[chosen-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args();out=a.out
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    if not (out/"cache.pt").exists():
        cache(out.parent/"random_positions92"/"verified",out)
    fit(out)
