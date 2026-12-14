"""Train a first-command adapter and replay it on the frozen collision benchmark."""
import argparse
import csv
import json
from functools import lru_cache, partial
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from contact_trigger_expert import consecutive_free, fork, mp, prefix, save_npz, st, write
from controllers.recovery.action_map import V_Z_DOWN, V_Z_UP
from post_loss import recovery_opening
from relational61 import load_model, sequence
from test_cylinder_state_policy import horizontal_angle
from train_contact_policy import rollout, strict_catch


@torch.no_grad()
def features(model,images,robot):
    hidden,numeric=model.encode(images,robot)
    pixels=images[:,[0,5,7]].float().permute(0,1,4,2,3)/255.
    motion=pixels[:,2:]-pixels[:,:2]
    pooled=F.avg_pool2d(motion.flatten(0,1),16).reshape(len(robot),-1)
    return torch.cat([hidden,numeric,pooled],dim=1)


def world_command(command,rotation):
    cmd=command.clamp(-1,1)
    z=cmd[:,2:]*torch.where(cmd[:,2:]>=0,V_Z_DOWN,V_Z_UP)
    return (rotation@torch.cat([cmd[:,:2],z],dim=1).unsqueeze(-1)).squeeze(-1)


def apply_weights(x,base,params):
    x=((x-params["mean"])/params["scale"]).clamp(-5,5)
    return (base+x@params["weights"]+params["bias"]).clamp(-1,1)


def train_head(x,base,rotation,target,sequence_loss=None,loss_history=None):
    widths=(256,54,x.shape[1]-310)
    floors=(.05,.1,.01)
    params=dict(mean=x.mean(0),scale=torch.cat([
        a.std(0,unbiased=False).clamp_min(floor)*width**.5
        for a,floor,width in zip(x.split(widths,dim=1),floors,widths)]))
    params["weights"]=torch.zeros((x.shape[1],3),requires_grad=True)
    params["bias"]=torch.zeros(3,requires_grad=True)
    opt=torch.optim.Adam([params["weights"],params["bias"]],lr=.018)
    goal=world_command(target,rotation)
    for step in range(201):
        if step==200 and loss_history is None:
            break
        cmd=apply_weights(x,base,params)
        world=world_command(cmd,rotation)
        horizontal=world[:,:2]
        direction=1-F.cosine_similarity(horizontal,goal[:,:2],dim=1,eps=1e-5)
        weight=goal[:,:2].norm(dim=1).clamp(max=1)
        action_loss=F.smooth_l1_loss(cmd,target,beta=.15)
        direction_loss=.35*(direction*weight).mean()
        regularization=.05*params["weights"].square().mean()
        path_loss=sequence_loss(world-goal) if sequence_loss is not None else cmd.new_zeros(())
        loss=action_loss+direction_loss+regularization+path_loss
        if loss_history is not None and step in (0,1,5,10,20,50,100,150,200):
            loss_history.append(dict(step=step, xyz=action_loss.item(), weighted_direction=direction_loss.item(),
                                     path=path_loss.item(),regularization=regularization.item(),total=loss.item()))
        if step==200:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k:v.detach() for k,v in params.items()}


def initial_xyz(model,images,robot,plan,*,params):
    return apply_weights(features(model,images,robot),plan[:,0,:3],params)


def stats(pred,expert):
    angles=[horizontal_angle(a,b) for a,b in zip(pred,expert)]
    valid=[v for v in angles if v is not None]
    return dict(n=len(angles),defined=len(valid),opposed=sum(v>90 for v in valid),
                median_deg=float(np.median(valid)),plus_xy=int(((pred[:,:2]>0).all(axis=1)).sum()))


def train(scenes,dataset,run,out):
    model=load_model(run/"candidate",256)
    records=json.loads((dataset/"acceptance.json").read_text())["records"]
    assert len({r["group"] for r in records})==len(records)
    rows=[]
    for r in records:
        frames,ix,h,actions,_,_,_=sequence(dataset,r["name"])
        images=torch.from_numpy(frames[ix[0]])[None]
        robot=torch.from_numpy(h[:1])
        with torch.no_grad():plan,_=model(images,robot)
        with np.load(dataset/"data"/(r["name"]+".npz")) as z:tick=int(z["trigger_tick"])
        snap=prefix(scenes/"train"/str(r["group"]))[1][tick][0]
        rot=torch.tensor(snap.data.xmat[snap.ids.hand_body].reshape(3,3),dtype=torch.float32)
        rows.append((features(model,images,robot)[0],plan[0,0,:3],rot,torch.from_numpy(actions[0,0,:3])))
    x,b,rot,y=map(torch.stack,zip(*rows))
    head=train_head(x,b,rot,y)
    held=[]
    for i in range(len(x)):
        mask=torch.arange(len(x))!=i
        fold=train_head(x[mask],b[mask],rot[mask],y[mask])
        held.append(apply_weights(x[i:i+1],b[i:i+1],fold)[0])
    out.mkdir(parents=True,exist_ok=True)
    torch.save(head,out/"first_xyz.pt")
    expert=world_command(y,rot).numpy()
    report={k:stats(world_command(v,rot).numpy(),expert) for k,v in (
        ("baseline",b),("fitted",apply_weights(x,b,head)),("leave_one_out_adapter",torch.stack(held)))}
    write(out/"training.json",dict(groups=[r["group"] for r in records],stats=report,base=str(run/"candidate")))
    print(report,flush=True)


def gap80(s,actions,post):
    if len(actions)<4 or post[:40,1].any():return None
    branch=fork(s)
    with recovery_opening(10):
        for action in actions[:4]:st.step_legal(branch,action)
    mujoco.mj_kinematics(branch.model,branch.data)
    hand=branch.ids.hand_body
    pos=branch.data.xpos[hand]+.103*branch.data.xmat[hand].reshape(3,3)[:,2]
    return 1000*float(np.linalg.norm(pos-branch.data.xpos[branch.ids.object_body]))


@lru_cache(None)
def load_head(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def compare(job):
    scenes,run,out,row,experts=job
    g=row["group"]
    ends,snaps,observed,_,_,_,_=prefix(scenes/"test"/str(g),history=True)
    model=load_model(run/"candidate",256)
    result={}
    for mode,tick in zip(("immediate","delayed"),ends):
        assert tick is not None
        s=snaps[tick][0]
        prior=consecutive_free(observed[:tick][::-1])
        callback=partial(initial_xyz,params=load_head(out/"first_xyz.pt"))
        _,new_act,new_post=rollout(model,tick,snaps,first_xyz=callback)
        save_npz(out/"traces"/f"{g}_{mode}.npz",actions=new_act,post=new_post,prior_free=prior)
        with np.load(run/"traces"/f"{g}_{mode}_candidate.npz") as z:old_act,old_post=z["actions"],z["post"]
        assert new_act[0,6]==old_act[0,6]
        result[mode]={}
        for key,actions,post in (("baseline",old_act,old_post),("first_xyz",new_act,new_post)):
            caught=strict_catch(post,prior,row["passive_fell"])
            if key=="baseline":assert caught==row["results"][mode]["candidate"]["caught"]
            rot=torch.tensor(s.data.xmat[s.ids.hand_body].reshape(1,3,3),dtype=torch.float32)
            world=world_command(torch.from_numpy(actions[0:1,:3]).float(),rot)[0].tolist()
            teacher=experts.get((g,mode))
            result[mode][key]=dict(caught=caught,gap80_mm=gap80(s,actions,post),world=world,
                                   angle=horizontal_angle(world,teacher) if teacher is not None else None)
    return dict(group=g,results=result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("train_scenes","dataset","test_scenes","run","out"):ap.add_argument(k,type=Path)
    args=ap.parse_args()
    st.init(mp.Lock())
    train(args.train_scenes,args.dataset,args.run,args.out)
    original=json.loads((args.run/"comparison.json").read_text())
    groups=json.loads((args.out/"training.json").read_text())["groups"]
    assert set(groups).isdisjoint(r["group"] for r in original["records"])
    with (args.run/"pairs/paths.csv").open() as f:
        experts={(int(r["group"]),r["mode"]):[float(r["cmd_mps_"+a]) for a in "xyz"] for r in csv.DictReader(f)
                 if r["policy"]=="expert" and int(r["ms"])==0}
    (args.out/"traces").mkdir(exist_ok=True)
    jobs=[(args.test_scenes,args.run,args.out,r,experts) for r in original["records"]]
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:rows=pool.map(compare,jobs)
    write(args.out/"evaluation.json",dict(subsets=original["groups"],records=rows))
