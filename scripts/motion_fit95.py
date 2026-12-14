"""Matched ablation of explicit, auxiliary-only and absent motion estimates."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dagger_fit import labels
from pack_position_data import read,write,digest
from train_active_catch import MotionReader,policy,objective

SEED=951215
MODES=("legacy","optimized","direct","auxiliary")


def aligned(out,groups,ticks,ids):
    parts=[]
    allowed=set(ids["train"]+ids["validation"])
    assert not allowed.intersection(ids["test"]) and len(allowed)==len(ids["train"])+len(ids["validation"])
    assert set(groups.tolist())==allowed
    for file in sorted(out.glob("*_*_*.npz")):
        kind=file.stem.split("_")[1]
        if kind not in ("train","validation"):
            continue
        with np.load(file) as z:
            assert set(z["groups"].tolist())<=set(ids[kind])
            parts.append((z["groups"],z["ticks"],z["truth"]))
    g,t,y=[np.concatenate(a) for a in zip(*parts)]
    assert y.shape==(len(groups),6) and np.isfinite(y).all()
    src=np.stack([g,t],1)
    dest=np.stack([groups,ticks],1)
    assert len(np.unique(src,axis=0))==len(src)
    i=np.lexsort((t,g))
    j=np.lexsort((ticks,groups))
    np.testing.assert_array_equal(src[i],dest[j])
    return y[i[np.argsort(j)]]


def metrics(estimate,truth,ticks):
    err=estimate-truth
    def row(v):
        return dict(n=int(v.sum()),mm=float(err[v,:3].norm(dim=1).mean()*1000),
                    mps=float(err[v,3:].norm(dim=1).mean()))
    return {str(t*20) if t>=0 else "all":row(ticks==t if t>=0 else ticks>=0)
            for t in (-1,0,1,2) if t<0 or (ticks==t).any()}


def weights(groups,train):
    _,inv,n=groups.unique(return_inverse=True,return_counts=True)
    w=1/n[inv].float()
    return w/w[train].mean()


def learn_motion(out,reader,raw,target,ticks,train,valid,w):
    torch.manual_seed(SEED)
    reader.center.copy_(raw[train].mean(0))
    reader.spread.copy_(raw[train].std(0).clamp_min(.01))
    reader.units.copy_(raw.new_tensor([.03]*3+[.7]*3))
    for layer in reader.motion:
        if isinstance(layer,nn.Linear):
            layer.reset_parameters()
    opt=torch.optim.AdamW(reader.motion.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,48,eta_min=.00005)
    idx=torch.where(train)[0]
    log=[];best=float("inf")
    data=((raw-reader.center)/reader.spread).clamp(-6,6)
    y=target/reader.units
    for epoch in range(1,49):
        for b in idx[torch.randperm(len(idx),device=idx.device)].split(512):
            pred=reader.motion(data[b])
            loss=F.smooth_l1_loss(pred,y[b],beta=.4,reduction="none").mean(1)
            loss=(loss*w[b]*(1+.5*(ticks[b]==0))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(reader.motion.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        with torch.no_grad():
            val=metrics(reader.predict(raw[valid]),target[valid],ticks[valid])
            score=sum(val[k]["mm"]/30+val[k]["mps"]/.7 for k in ("all","0"))
            log.append(dict(epoch=epoch,score=score,validation=val))
            if score<best:
                best=score;chosen=epoch
                state={k:v.cpu().clone() for k,v in reader.state_dict().items()}
    reader.load_state_dict(state)
    write(out/"reader_fit.json",dict(chosen=chosen,history=log))
    print("motion",log[chosen-1],flush=True)


@torch.no_grad()
def inputs(x,reader,mode):
    assert mode in MODES and x.shape[1]==206
    if mode=="legacy":
        return x
    if mode=="optimized":
        return torch.cat([x[:,:120],reader.predict(x[:,:120]),x[:,126:]],1)
    return torch.cat([x[:,:120],x[:,126:]],1)


def initialize(mode):
    torch.manual_seed(SEED)
    net=policy(206)
    with torch.no_grad():
        net[0].weight[:,120:126].zero_()
        if mode in ("direct","auxiliary"):
            layer=nn.Linear(200,256)
            layer.weight.copy_(torch.cat([net[0].weight[:,:120],net[0].weight[:,126:]],1))
            layer.bias.copy_(net[0].bias)
            net[0]=layer
    return net


def fit_action(dest,mode,reader,cache,extra,truth,train,valid,w):
    dest.mkdir(exist_ok=True)
    xx,yy,n=extra
    xx=inputs(xx,reader,mode)
    x=inputs(cache["x"],reader,mode)
    y=cache["y"]
    mean=x[train].mean(0);std=x[train].std(0).clamp_min(.01)
    x=((x-mean)/std).clamp(-6,6)
    xx=((xx-mean)/std).clamp(-6,6)
    net=initialize(mode).cuda()
    aux=nn.Linear(128,6).cuda() if mode=="auxiliary" else None
    params=list(net.parameters())+(list(aux.parameters()) if aux is not None else [])
    opt=torch.optim.AdamW(params,lr=.0015,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.00005)
    idx=torch.where(train)[0]
    target=truth/truth.new_tensor([.03]*3+[.7]*3)
    log=[];best=float("inf")
    torch.manual_seed(SEED)
    for epoch in range(1,25):
        net.train()
        for b in idx[torch.randperm(len(idx),device=x.device)].split(512):
            q=torch.randint(len(xx),(32,),device=x.device)
            h=torch.cat([x[b],xx[q]])
            for layer in list(net.children())[:-1]:
                h=layer(h)
            err=objective(net[-1](h),torch.cat([y[b],yy[q]]))
            loss=((err[:len(b)]*w[b]).sum()+err[len(b):].sum())/len(err)
            if aux is not None:
                # Only expert windows have synchronized ground truth. The auxiliary
                # prediction is never an input to the four action outputs.
                side=F.smooth_l1_loss(aux(h[:len(b)]),target[b],beta=.4,reduction="none").mean(1)
                loss=loss+.25*(side*w[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            pred=net(x[valid])
            score=float((objective(pred,y[valid])*w[valid]).sum()/w[valid].sum())
            log.append(dict(epoch=epoch,validation=score,xyz_mae=float((pred[:,:3].tanh()-y[valid,:3]).abs().mean()),
                            grip_accuracy=float(((pred[:,3]>0)==(y[valid,3]>0)).float().mean())))
            if score<best:
                best=score;chosen=epoch
                torch.save(dict(mean=mean.cpu(),std=std.cpu(),
                                weights={k:v.cpu() for k,v in net.state_dict().items()}),dest/"policy.pt")
    include=mode in ("legacy","optimized")
    state={k:v.cpu() for k,v in reader.state_dict().items() if include or not k.startswith("motion.")}
    torch.save(state,dest/"reader.pt")
    report=dict(mode=mode,include_motion=include,input_dim=x.shape[1],chosen=chosen,history=log,
                corrections=len(xx),corrected_scenes=n,sha256=digest(dest/"policy.pt"),
                reader_sha256=digest(dest/"reader.pt"),auxiliary_weight=.25 if aux is not None else 0)
    write(dest/"fit.json",report)
    print(mode,log[chosen-1],flush=True)


def run(out):
    torch.set_num_threads(1)
    old=out.parent/"active93"
    ids=read(old/"split.json")
    cache=torch.load(old/"cache.pt",map_location="cuda",weights_only=True)
    g,t=cache["groups"],cache["ticks"]
    train=torch.isin(g,g.new_tensor(ids["train"]))
    valid=torch.isin(g,g.new_tensor(ids["validation"]))
    assert (train^valid).all()
    truth=torch.from_numpy(aligned(out,g.cpu().numpy(),t.cpu().numpy(),ids)).cuda()
    w=weights(g,train)
    extra=labels(out.parent/"dagger94",2)
    reader=MotionReader().cuda().eval()
    assert digest(old/"reader.pt")==digest(out.parent/"dagger94/round2/reader.pt")
    reader.load_state_dict(torch.load(old/"reader.pt",weights_only=True,map_location="cuda"))
    raw=cache["x"][:,:120]
    with torch.no_grad():
        pred=reader.predict(raw)
        torch.testing.assert_close(pred,cache["x"][:,120:126],atol=1e-4,rtol=1e-4)
        baseline=metrics(pred[valid],truth[valid],t[valid])
    print("original",baseline,flush=True)
    fit_action(out/"legacy","legacy",reader,cache,extra,truth,train,valid,w)
    learn_motion(out,reader,raw,truth,t,train,valid,w)
    with torch.no_grad():
        after=metrics(reader.predict(raw[valid]),truth[valid],t[valid])
    write(out/"motion.json",dict(seed=SEED,split={k:len(v) for k,v in ids.items()},
          train_windows=int(train.sum()),validation_windows=int(valid.sum()),legacy=baseline,optimized=after))
    for mode in MODES[1:]:
        fit_action(out/mode,mode,reader,cache,extra,truth,train,valid,w)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
