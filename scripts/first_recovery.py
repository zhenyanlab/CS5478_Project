"""Matched fine-tuning for image motion and the first action after a physical release."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from relational61 import sequence, camera, st
from models.relational_catch import RelationalCatch, MotionCatch, perception_loss
from plan60 import plan_loss
from training.cylinder_fusion import project_point
from training.full_arm_camera import FULL_ARM_CAMERA
from training.screen_motion import projection_matrix, screen_motion_loss


def screen_targets(scene, physical):
    return np.asarray([project_point(scene,p[6:9],256,256) for p in physical],np.float32)


def vision_loss(logits,uv,target,grid):
    valid=torch.isfinite(target).all(-1)&(target>=0).all(-1)&(target<256).all(-1)
    target=target.nan_to_num().clamp(-1024,1024)
    def masked(val,mask):
        return (val*mask).sum()/mask.sum().clamp_min(1)
    dist=(grid-target.unsqueeze(-2)).square().sum(-1)
    truth=(-dist/32).softmax(-1)
    heat=masked(-(truth*logits.log_softmax(-1)).sum(-1),valid)
    error=(uv.float()-target)
    position=masked(F.smooth_l1_loss(error/8,torch.zeros_like(error),reduction="none").mean(-1),valid)
    loss=heat+.15*position
    for lag in (1,2):
        diff=(error[:,lag:]-error[:,:-lag])/(4*lag)
        loss=loss+.25*masked(F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction="none").mean(-1),
                              valid[:,lag:]&valid[:,:-lag])
    return loss


def first_action_penalty(plan,action,first):
    xyz=F.smooth_l1_loss(plan[:,0,:3],action[:,0,:3],beta=.1,reduction="none").mean(-1)
    grip=F.binary_cross_entropy_with_logits(plan[:,0,3],(action[:,0,3]>0).float(),reduction="none")
    return ((xyz+.2*grip)*first).mean()


def training_batches(root,names,projected):
    rng=np.random.default_rng(631);buf=[]
    for name in rng.permutation(names):
        frames,ix,robot,action,valid,physical,red=sequence(root,name)
        for j in rng.permutation(len(ix)):
            buf.append((frames[ix[j]],robot[j],action[j],valid[j],physical[j],red[j],projected[name][ix[j]],j==0))
            if len(buf)==16:
                yield tuple(np.stack(v) for v in zip(*buf))
                buf=[]
    if buf:
        yield tuple(np.stack(v) for v in zip(*buf))


def pretrain_detector(model,inputs,positions):
    # Pooled full frames use exactly the same pixel grid as MotionCatch.locate.
    data=torch.from_numpy(np.stack(inputs)).cuda()
    truth=torch.from_numpy(np.stack(positions)).cuda()
    opt=torch.optim.Adam(model.detector.parameters(),lr=.02)
    gen=torch.Generator(device="cuda").manual_seed(632)
    for _ in range(400):
        indices=torch.randint(len(data),(16,),generator=gen,device="cuda")
        x=data[indices]
        b,t,c,h,w=x.shape
        logits=model.detector(x.reshape(b*t,c,h,w)).reshape(b,t,-1)
        loss=vision_loss(logits,logits.softmax(-1)@model.grid,truth[indices],model.grid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return float(loss.detach())


def train(root,source,manifest,out,variant,failed,consistency=False):
    out.mkdir(exist_ok=True,parents=True)
    names=json.loads(manifest.read_text())
    assert len(names)==len(set(names)) and names
    ck=torch.load(source/"w256.pt",map_location="cpu",weights_only=True)
    assert ck["width"]==256 and ck["camera"]==FULL_ARM_CAMERA
    torch.manual_seed(631)
    torch.set_num_threads(2)
    model=MotionCatch(256) if variant else RelationalCatch(256)
    resume_motion=variant and ck.get("architecture")=="motion_first"
    if consistency and not variant:raise ValueError("Screen-motion training requires the motion model")
    if resume_motion and failed:raise ValueError("The visual detector is already pretrained")
    missing=model.load_state_dict(ck["model"],strict=False)
    assert not missing.unexpected_keys and all(k.startswith(("detector.","grid","motion_")) for k in missing.missing_keys)
    del ck
    model.cuda().train()
    sim,_=st.make_cylinder_sim()
    scene=camera(sim,FULL_ARM_CAMERA)
    matrix=projection_matrix(scene).cuda() if consistency else None
    projected={}
    inputs=[];positions=[]
    def add_clip(frames,uv):
        x=torch.from_numpy(frames).permute(0,3,1,2).float()/255.
        inputs.append(F.avg_pool2d(x,4).numpy());positions.append(uv)
    for i,name in enumerate(names):
        with np.load(root/"labels"/(name+".npz")) as z:
            projected[name]=screen_targets(scene,z["physical"])
        if variant and not resume_motion and i%4==0:
            with np.load(root/"data"/(name+".npz")) as z:
                add_clip(z["frames"][:8],projected[name][:8])
    num_failed=0
    if variant and failed:
        for p in sorted(failed.glob("*.npz")):
            with np.load(p) as z:
                add_clip(z["frames"],z["uv"])
            num_failed+=1
    warm_loss=pretrain_detector(model,inputs,positions) if variant and not resume_motion else None
    del inputs,positions
    opt=torch.optim.Adafactor(model.parameters(),lr=.001)
    opt.zero_grad(set_to_none=True)
    n=first_count=pending=0
    total=0.
    total_projection=0.
    def update():
        for param in model.parameters():
            if param.grad is not None:param.grad.div_(pending)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();opt.zero_grad(set_to_none=True)
    for arrays in training_batches(root,names,projected):
        img,h,y,valid,phy,red,uv,first=[torch.as_tensor(v,device="cuda") for v in arrays]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            if variant:
                a,g,logits,pixels=model.with_motion(img,h)
            else:
                a,g=model(img,h)
        a=a.float()
        loss=plan_loss(a,y,valid,5)+.35*perception_loss(g.float(),phy,red)
        if variant:
            loss=loss+.30*vision_loss(logits.float(),pixels.float(),uv,model.grid)+3*first_action_penalty(a,y,first)
        if consistency:
            projection=screen_motion_loss(matrix,g.float(),phy,uv)
            loss=loss+.5*projection
            total_projection+=len(h)*projection.detach().item()
        if not torch.isfinite(loss):raise ValueError("nonfinite training loss")
        bs=len(h);(loss*bs).backward();pending+=bs;n+=bs;total+=bs*loss.item()
        first_count+=int(first.sum())
        if pending==64:
            update();pending=0
    if pending:update()
    assert first_count==len(names)
    tmp=out/"w256.partial.pt"
    architecture="motion_first" if variant else "original"
    torch.save(dict(architecture=architecture,width=256,camera=FULL_ARM_CAMERA,model=model.state_dict()),tmp)
    tmp.replace(out/"w256.pt")
    stats=dict(architecture=architecture,source=str(source),sequences=first_count,windows=n,
               extra_first_action_weight=3 if variant else 0,visual_only_failed_sequences=num_failed,
               vision_warmup_loss=warm_loss,loss=total/n,screen_motion_weight=.5 if consistency else 0.,
               mean_screen_motion_loss=total_projection/n if consistency else None)
    (out/"training.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("data","source","manifest","out"):ap.add_argument(key,type=Path)
    ap.add_argument("--motion",action="store_true")
    ap.add_argument("--failed",type=Path)
    ap.add_argument("--screen-motion",action="store_true")
    args=ap.parse_args()
    train(args.data,args.source,args.manifest,args.out,args.motion,args.failed,args.screen_motion)
