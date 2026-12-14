"""Train the width-256 policy on complete demonstrations and evaluate it closed loop."""
import argparse
import json
import time
from pathlib import Path
from functools import lru_cache
import multiprocessing as mp

import numpy as np
import torch

from whole58 import WholeHistory256, read, save, st, rollout
from models.relational_catch import RelationalCatch, MotionCatch, perception_loss, geometry_target
from plan60 import targets, plan_loss
from physical61 import quantities
from state56 import camera
from report53 import verify
from training.sphere_rescue import SPHERE_CAMERA

TRAIN_WIDTH = 256


def dataset_camera(root):
    path = root / "camera.json"
    return read(path) if path.is_file() else SPHERE_CAMERA


def fileset(root):
    return sorted(p.stem for p in (root/"labels").glob("heavy*.npz") if ".partial." not in p.name)


def sequence(root,name):
    with np.load(root/"data"/(name+".npz")) as z,np.load(root/"labels"/(name+".npz")) as geom:
        preset=json.loads(str(z["camera_preset"])) if "camera_preset" in z else SPHERE_CAMERA
        if preset != dataset_camera(root):raise ValueError(f"Unexpected camera for {name}")
        assert z["ball_mass_kg"]==.08 and z["held_steps"]>=6000 and str(z["name"])==str(geom["name"])==name
        np.testing.assert_allclose(z["times"],geom["times"],rtol=0,atol=1e-8)
        frames=z["frames"];h=z["proprio"];yy=z["y"];p=geom["physical"]
        assert frames.shape==(len(yy)+7,256,256,3) and p.shape==(len(frames),21)
        ix=np.arange(len(yy))[:,None]+np.arange(8)
        state=np.concatenate([h,p[ix,:6]],axis=2)
        y,valid=targets(yy)
        return frames,ix,state,y,valid,p[7:],geom["red_in_view"][7:]


def batches(root,names,seed,size=16):
    rng=np.random.default_rng(seed);buffer=[]
    for index in rng.permutation(len(names)):
        frames,indices,*arrays=sequence(root,names[index])
        for row in rng.permutation(len(indices)):
            buffer.append((frames[indices[row]],*[a[row] for a in arrays]))
            if len(buffer)==size:
                yield tuple(np.stack(v) for v in zip(*buffer))
                buffer=[]
    if buffer:yield tuple(np.stack(v) for v in zip(*buffer))


def init_model(root,names,width):
    torch.manual_seed(61001)
    model=RelationalCatch(width)
    # Estimate normalization once from exactly the same initial examples for both widths.
    sums=np.zeros((256,256,3));state=np.zeros(54);sq=np.zeros(54);n=0
    for name in names:
        f,ix,h,*_=sequence(root,name)
        sums+=f[7:].sum(0,dtype=np.float64);state+=h.sum((0,1),dtype=np.float64)
        sq+=np.square(h,dtype=np.float64).sum((0,1));n+=len(ix)
    mean=state/(8*n)
    model.background.copy_(torch.from_numpy(sums/n/255))
    model.robot_mean.copy_(torch.from_numpy(mean))
    model.robot_scale.copy_(torch.from_numpy(np.sqrt((sq/(8*n)-mean**2).clip(0)).clip(.03)))
    return model


def fit(root,out,width,names,stage,initialize_from=None):
    path=out/f"w{width}.pt"
    if path.exists():
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck.get("camera",SPHERE_CAMERA)!=dataset_camera(root):raise ValueError("Checkpoint camera mismatch")
        if ck["stage"]==stage:return
        assert ck["stage"]==stage-1
        model=RelationalCatch(width);model.load_state_dict(ck["model"])
    else:
        assert stage==0
        model=init_model(root,names[:32],width)
        if initialize_from:
            old=torch.load(initialize_from,map_location="cpu",weights_only=True)
            with torch.no_grad():
                for key,param in model.named_parameters():
                    param.copy_(old["model"][key])
    model=model.cuda().train()
    # Factored second moment keeps the entire full-image projection trainable on 12 GB.
    opt=torch.optim.Adafactor(model.parameters(),lr=.001)
    if path.exists():opt.load_state_dict(ck["optimizer"])
    opt.zero_grad(set_to_none=True);totals=np.zeros(3);n=0;pending=0
    for arrays in batches(root,names,61001+stage):
        pixels,robot,action,valid,physical,red=[torch.from_numpy(a).cuda() for a in arrays]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred,geom=model(pixels,robot)
        behavior=plan_loss(pred.float(),action,valid,5)
        perception=perception_loss(geom.float(),physical,red)
        loss=behavior+.35*perception
        if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
        (loss*len(robot)).backward();pending+=len(robot);n+=len(robot)
        if pending==64:
            for parameter in model.parameters():
                if parameter.grad is not None:parameter.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();opt.zero_grad(set_to_none=True);pending=0
        totals+=np.array([loss.item(),behavior.item(),perception.item()])*len(robot)
    if pending:
        for parameter in model.parameters():
            if parameter.grad is not None:parameter.grad.div_(pending)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    temp=path.with_suffix(".partial.pt")
    torch.save(dict(width=width,stage=stage,camera=dataset_camera(root),model=model.state_dict(),optimizer=opt.state_dict()),temp)
    temp.replace(path)
    log=dict(width=width,stage=stage,n=n,loss=(totals/n).tolist(),parameters=sum(p.numel() for p in model.parameters()))
    save(out/f"w{width}_{stage}.json",log);print(log,flush=True)


def training(root,out,goal,initialize_from=None):
    torch.set_num_threads(2);out.mkdir(exist_ok=True,parents=True)
    consumed=set();stage=0
    while len(consumed)<goal:
        manifest=out/f"chunk_{stage}.json";needed=min(64 if stage==0 else 256,goal-len(consumed))
        if manifest.exists():names=read(manifest)
        else:
            ready=sorted(set(fileset(root))-consumed)
            if len(ready)<needed:time.sleep(10);continue
            names=ready[:needed];save(manifest,names)
        assert len(names)==len(set(names))==needed and consumed.isdisjoint(names)
        consumed.update(names)
        checkpoint = out / f"w{TRAIN_WIDTH}.pt"
        if not ((out / f"w{TRAIN_WIDTH}_{stage}.json").exists() and checkpoint.exists()):
            fit(root, out, TRAIN_WIDTH, names, stage,initialize_from)
        stage+=1
    names=sorted(consumed);save(out/"train_ids.json",names)
    # Finish with a full shuffled pass after the incremental pass.
    fit(root, out, TRAIN_WIDTH, names, stage)
    save(out/"training.json",dict(width=TRAIN_WIDTH,sequences=len(names),stages=stage+1,mass_kg=.08,passes=2))


class Sensor(WholeHistory256):
    def capture(self,sim,previous):
        super().capture(sim,previous)
        # FK requires only robot joints, robot velocities, and the fixed tool offset.
        import copy,mujoco
        d=copy.copy(sim.data);mujoco.mj_fwdPosition(sim.model,d)
        h=sim.ids.hand_body
        pos=d.xpos[h]+.103*d.xmat[h].reshape(3,3)[:,2]
        jac=np.empty((3,sim.model.nv));mujoco.mj_jac(sim.model,d,jac,None,pos,h)
        self.proprio[-1]=np.r_[self.proprio[-1],pos,jac@d.qvel].astype(np.float32)


@lru_cache(None)
def load_model(out,width):
    torch.set_num_threads(1)
    ck=torch.load(out/f"w{width}.pt",weights_only=True,map_location="cpu")
    model=MotionCatch(width) if ck.get("architecture")=="motion_first" else RelationalCatch(width)
    model.camera_preset=ck.get("camera",SPHERE_CAMERA)
    model.load_state_dict(ck["model"]);return model.eval()


def evaluate(job):
    test,out,width,g,subset=job
    entries=[r for r in read(test/"primary2000.json")[:subset] if r["group"]==g]
    folder=out/("eval"+str(subset));folder.mkdir(exist_ok=True)
    records=folder/f"actions_{width}";records.mkdir(exist_ok=True)
    final=folder/f"w{width}_{g}.json"
    if final.exists():return
    p=test/"test"/str(g);cases=read(p/"cases.json");model=load_model(out,width);rows=[]
    for r in entries:
        k=r["id"];assert r["grams"]==80 and cases[k]["spec"]["ball_mass_kg"]==.08
        metrics=[]
        @torch.inference_mode()
        def predict(features):
            pred,geom=model(torch.from_numpy(features["images"])[None],torch.from_numpy(features["proprio"])[None])
            a=pred[0,0].numpy().copy();a[3]=1 if a[3]>=0 else -1
            # Diagnostic truth is read only after computing the action.
            if not metrics:
                target=geometry_target(torch.tensor(features["diagnostic"][None],dtype=torch.float32))
                error=geom[0,:6]-target[0,:6]
                metrics.append([100.*float(error[:3].norm()),float(error[3:].norm())])
            return a.clip(-1,1)
        def diagnostic(s):return quantities(s,camera(s,model.camera_preset),True)[0]
        report,_=rollout(st.base,p,cases[k],predict,opening=10,sensor_cls=Sensor,extra_state=diagnostic,
                         record_path=records/f"fresh_{g}_{k}.npz",camera_preset=model.camera_preset)
        rows.append(dict(split="fresh",**r,**report,position_error_mm=metrics[0][0],velocity_error_mps=metrics[0][1]))
    save(final,rows)


def evaluate_all(test,out,count):
    rows=read(test/"primary2000.json")[:count];groups=sorted({r["group"] for r in rows})
    width = TRAIN_WIDTH
    jobs=[(test,out,width,g,count) for g in groups]
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        for _ in pool.imap_unordered(evaluate,jobs):pass
    folder=out/("eval"+str(count))
    results=sum([read(folder/f"w{width}_{g}.json") for g in groups],[])
    assert {(r["group"],r["id"]) for r in rows}=={(r["group"],r["id"]) for r in results}
    verify(folder,str(width),results)
    stats={str(width):dict(n=len(results),caught=sum(r["caught"] for r in results),
        median_position_error_mm=float(np.median([r["position_error_mm"] for r in results])),
        median_velocity_error_mps=float(np.median([r["velocity_error_mps"] for r in results])))}
    save(folder/"summary.json",stats);print(stats)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["train","evaluate"])
    ap.add_argument("data",type=Path);ap.add_argument("out",type=Path);ap.add_argument("count",type=int)
    ap.add_argument("--initialize-from",type=Path)
    args=ap.parse_args()
    if args.mode=="train":training(args.data,args.out,args.count,args.initialize_from)
    else:evaluate_all(args.data,args.out,args.count)
