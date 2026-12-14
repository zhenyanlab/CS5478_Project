"""Learn image landmarks and world motion. Simulation labels are used during training only."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from natural_impacts import write


class MotionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector=nn.Sequential(nn.Conv2d(3,20,3,padding=1),nn.SiLU(),
                                    nn.Conv2d(20,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,2,1))
        self.motion=nn.Sequential(nn.Linear(8*8+7*4+3*9+1,96),nn.SiLU(),nn.Linear(96,64),
                                  nn.SiLU(),nn.Linear(64,6))
        self.register_buffer("center",torch.zeros(self.motion[0].in_features))
        self.register_buffer("spread",torch.ones_like(self.center))
        self.register_buffer("units",torch.tensor([.15,.15,.15,1.,1.,1.]))
        axis=torch.arange(64)*4.+1.5
        y,x=torch.meshgrid(axis,axis,indexing="ij")
        self.register_buffer("grid",torch.stack([x,y],dim=-1).reshape(-1,2))

    def heat(self,rgb):
        x=F.avg_pool2d(rgb.permute(0,3,1,2).float()/255.,4)
        return self.detector(x).flatten(2)

    def marks(self,rgb):
        heat=self.heat(rgb)
        peak,idx=heat.max(-1)
        offset=self.grid[None,None]-self.grid[idx][:,:,None]
        nearby=(offset.square().sum(-1)<14**2)
        prob=(heat*2).masked_fill(~nearby,-1e4).softmax(-1)
        uv=prob@self.grid
        radius=(prob*offset.square().sum(-1)).sum(-1).sqrt()/8
        valid=(peak.sigmoid()>.25).float()
        return torch.cat([((uv-127.5)/64)*valid[:,:,None],peak.sigmoid()[:,:,None],
                          (radius*valid)[:,:,None]],-1).flatten(1)

    def vector(self,marks,robot,tick):
        m=marks.reshape(-1,8,2,4)
        uv=m[:,:,:,:2]
        valid=(m[:,:,:,2]>.25).float()
        delta=(uv[:,1:]-uv[:,:-1])*valid[:,1:, :,None]*valid[:,:-1,:,None]
        robot=robot[:,[-4,-2,-1]]
        sig=torch.cat([robot[:,:,-6:],robot[:,:,[2,3,12]]],-1)
        return torch.cat([marks.flatten(1),delta.flatten(1),sig.flatten(1),tick.reshape(-1,1)/10],dim=1)

    def predict(self,v):
        return self.motion(((v-self.center)/self.spread).clamp(-6,6))*self.units


def train(out):
    rng=np.random.default_rng(81031)
    torch.manual_seed(81031)
    m=MotionReader().cuda()
    files=sorted((out/"train").glob("*.npz"))
    import json
    assert len(files)==len(json.loads((out/"training_manifest.json").read_text()))
    valid=set(rng.permutation(len(files))[::6].tolist())
    frames=[]; labels=[]; seqs=[]
    for i,f in enumerate(files):
        with np.load(f) as z:
            seqs.append((len(frames),len(z["frames"]),z["robot"],z["truth"],i in valid))
            frames.extend(z["frames"]);labels.extend(z["uv"])
    # Keep uint8 on device; the dense supervision never enters the control path.
    rgb=torch.tensor(np.stack(frames),device="cuda")
    uv=torch.tensor(np.stack(labels),device="cuda",dtype=torch.float32)
    train_ids=torch.tensor([j for start,n,_,_,val in seqs if not val for j in range(start,start+n)],device="cuda")
    opt=torch.optim.AdamW(m.detector.parameters(),lr=.003)
    for _ in range(480):
        ix=train_ids[torch.randint(len(train_ids),(32,),device="cuda")]
        target=(m.grid[None,None]-uv[ix,:,None]).square().sum(-1)
        target=torch.exp(-target/32).nan_to_num()
        logits=m.heat(rgb[ix])
        loss=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
        loss=(loss*(1+90*target)).mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        marks=torch.cat([m.marks(b) for b in rgb.split(48)])
    vectors=[];targets=[];val_mask=[];ticks=[]
    for start,n,robot,truth,val in seqs:
        ix=torch.arange(n-7,device="cuda")[:,None]+torch.arange(8,device="cuda")
        jt=torch.arange(n-7,device="cuda")
        vectors.append(m.vector(marks[start+ix],torch.tensor(robot,device="cuda")[ix],jt))
        targets.extend(truth[7:]);ticks.extend(range(n-7));val_mask.extend([val]*(n-7))
    x=torch.cat(vectors);y=torch.tensor(np.stack(targets),device="cuda").float()
    validation=torch.tensor(val_mask,device="cuda");j=torch.tensor(ticks,device="cuda")
    m.center.copy_(x[~validation].mean(0));m.spread.copy_(x[~validation].std(0).clamp_min(.05))
    opt=torch.optim.AdamW(m.motion.parameters(),lr=.001,weight_decay=.008)
    strata=[torch.where(~validation&mask)[0] for mask in (j==0,(j>0)&(j<=2),j>2)]
    best=float("inf")
    for step in range(801):
        ids=torch.cat([pool[torch.randint(len(pool),(24,),device="cuda")] for pool in strata])
        pred=m.predict(x[ids])
        loss=F.smooth_l1_loss(pred/m.units,y[ids]/m.units,beta=.25)
        opt.zero_grad();loss.backward();opt.step()
        if step%20==0:
            with torch.no_grad():
                err=((m.predict(x)-y)/m.units).abs().mean(1)
                score=float(torch.stack([err[validation&mask].mean() for mask in (j==0,(j>0)&(j<=2),j>2)]).mean())
            if score<best:
                best=score
                torch.save(m.state_dict(),out/"motion.pt")
    m.load_state_dict(torch.load(out/"motion.pt",weights_only=True))
    with torch.no_grad():
        pr=m.predict(x)
        def quality(mask):
            a,b=pr[mask,3:5],y[mask,3:5]
            moving=b.norm(dim=-1)>.2
            return dict(n=len(b),moving=int(moving.sum()),same_half_plane=int(((a*b).sum(-1)[moving]>0).sum()),
                        xy_speed_error=float((a-b).norm(dim=-1).mean()))
    report=dict(train_groups=len(files)-len(valid),validation_groups=len(valid),total_frames=len(rgb),
                training_windows=int((~validation).sum()),first_validation=quality(validation&(j==0)),
                later_validation=quality(validation&(j>0)),selection_error=best)
    write(out/"fit.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    train(p.parse_args().out)
