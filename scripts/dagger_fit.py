"""Aggregate expert corrections with the original training set and run a matched no-label control."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from pack_position_data import digest,read,write
from train_active_catch import policy,objective


def correction(d,j):
    cmd=d["commands"]
    full=d[f"solution{j}"]
    assert 0<j<min(len(cmd),len(full))
    np.testing.assert_array_equal(cmd[:j],full[:j])
    np.testing.assert_array_equal(d["post"][:j*10],d[f"trace{j}"][:j*10])
    # Only the decision at the actual state is supervised. No rollout prefix
    # action or hypothetical state from the oracle's suffix becomes a label.
    x=d[f"x{j}"]
    y=full[j,[0,1,2,6]]
    assert x.shape==(206,) and np.isfinite(x).all() and np.isfinite(y).all()
    assert abs(y).max()<=1 and abs(y[3])==1
    return x,y


def labels(out,round_no):
    observations=[];targets=[];groups=[]
    old=out.parent/"active93"
    ids=read(old/"split.json")
    unused=set(ids["validation"]+ids["test"])
    unused.update(r["group"] for r in read(old/"random_rows.json"))
    unused.update(g for s in read(out/"plan.json")["blind"] for g in s["groups"])
    for k in range(1,round_no+1):
        batch=read(out/f"collection{k}.json")
        for r in batch["rows"]:
            if not r["labels"]:
                continue
            assert not r["original"]["active"] and r["group"] not in unused
            with np.load(out/f"labels{k}"/f"{r['group']}.npz") as d:
                for case in r["labels"]:
                    assert case["stats"]["active"]
                    x,y=correction(d,case["step"])
                    observations.append(x);targets.append(y);groups.append(r["group"])
    return (torch.from_numpy(np.stack(observations)).float().cuda(),
            torch.from_numpy(np.stack(targets)).float().cuda(),len(set(groups)))


def train(out,round_no,control=False):
    name="control" if control else "round"
    old=out.parent/"active93"
    src=old if round_no==1 else out/f"{name}1"
    dest=out/f"{name}{round_no}"
    dest.mkdir(exist_ok=True)
    if (dest/"fit.json").exists():
        assert digest(dest/"policy.pt")==read(dest/"fit.json")["sha256"]
        return
    torch.set_num_threads(1)
    torch.manual_seed(9500+round_no)
    original=torch.load(old/"cache.pt",weights_only=True,map_location="cuda")
    ids=read(old/"split.json")
    train=torch.isin(original["groups"],torch.tensor(ids["train"],device="cuda"))
    valid=torch.isin(original["groups"],torch.tensor(ids["validation"],device="cuda"))
    assert (train^valid).all()
    parent=torch.load(src/"policy.pt",map_location="cuda",weights_only=True)
    net=policy(206).cuda()
    net.load_state_dict(parent["weights"])
    def scale(x):
        return ((x-parent["mean"])/parent["std"]).clamp(-6,6)
    x=scale(original["x"]);y=original["y"]
    xx,yy,n=labels(out,round_no)
    xx=scale(xx)
    idx=torch.where(train)[0]
    _,inverse,count=original["groups"].unique(return_inverse=True,return_counts=True)
    weight=1/count[inverse].float()
    weight=weight/weight[train].mean()
    opt=torch.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.01)
    log=[]
    for epoch in range(5):
        if epoch:
            net.train()
            for b in idx[torch.randperm(len(idx),device="cuda")].split(512):
                q=torch.randint(len(xx),(32,),device="cuda")
                extra=idx[torch.randint(len(idx),(32,),device="cuda")]
                xq,yq=(x[extra],y[extra]) if control else (xx[q],yy[q])
                pred=net(torch.cat((x[b],xq)))
                err=objective(pred,torch.cat((y[b],yq)))
                loss=((err[:-32]*weight[b]).sum()+err[-32:].sum())/len(err)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
        net.eval()
        with torch.no_grad():
            val=objective(net(x[valid]),y[valid])
            log.append(dict(epoch=epoch,validation=float((val*weight[valid]).sum()/weight[valid].sum()),
                            correction=float(objective(net(xx),yy).mean())))
    shutil.copyfile(old/"reader.pt",dest/"reader.pt")
    torch.save(dict(mean=parent["mean"].cpu(),std=parent["std"].cpu(),
                    weights={k:v.cpu() for k,v in net.state_dict().items()}),dest/"policy.pt")
    report=dict(input_dim=206,control=control,round=round_no,source=digest(src/"policy.pt"),
                sha256=digest(dest/"policy.pt"),reader_sha256=digest(dest/"reader.pt"),
                corrections=0 if control else len(xx),corrected_scenes=0 if control else n,history=log)
    write(dest/"fit.json",report)
    print(name,log[0],log[-1],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("round",type=int,choices=(1,2))
    args=parser.parse_args()
    for control in (False,True):
        train(args.out,args.round,control)
