"""Fine-tune identical policies with the visual reader frozen or trainable."""
import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from contact_trigger_expert import fork, mp, prefix, st, write
from diagnose_truth_pursuit import run_observed
from evaluate_timed_intercept import run_case
from learn_unified_grasp import apply_action, features, loss, targets, weights
from paired_random_releases import read
from physical61 import camera, quantities
from post_loss import recovery_opening
from run_visual_intercept import FULL_ARM_CAMERA, load_reader
from train_binary_grasp import first_event


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch_features(marks, pred, robot, tick):
    current=robot[:,-1]
    xy=marks.reshape(-1,8,2,4)[:,:,:,:2]
    return torch.cat((pred,current[:,-6:],current[:,[2,3,10,11,12,13]],current[:,27:34],
                      marks[:,-1],(xy[:,-1]-xy[:,-3]).flatten(1),tick.clamp(max=20)[:,None]/10),dim=1)


def label_group(job):
    root,out,paired,r=job
    g=r["group"]
    ids,snaps,*_=prefix(root/"train"/str(g))
    initial=snaps[ids[0]][0]
    view=camera(initial,FULL_ARM_CAMERA)
    labels={}
    for kind in ("hold","retry"):
        if not r.get(kind+"_caught"):continue
        with np.load(paired/"demonstrations"/f"{g}_{kind}.npz") as z:
            commands,expected=z["actions"],z["post"]
        target=[]
        def teacher(sim,tick):
            q,_=quantities(sim,view,True)
            target.append(np.r_[q[6:9]-q[:3],q[9:12]])
            return commands[tick]
        with recovery_opening(10):
            ok,actions,post=run_observed(fork(initial),teacher)
        assert ok
        np.testing.assert_array_equal(commands,actions)
        np.testing.assert_array_equal(expected,post)
        labels[kind]=np.asarray(target,dtype=np.float32)
    np.savez_compressed(out/"truth"/f"{g}.npz",**labels)


def records(out):
    runs=out.parent
    jobs=[]
    for name in read(runs/"unified_grasp87"/"fit.json")["sources"]:
        paired=runs/name;root=Path(read(paired/"scenes.json")["source"])
        for r in read(paired/"manifest.json")["rows"]:
            if r.get("hold_caught") or r.get("retry_caught"):
                jobs.append((root,out,paired,r))
    return jobs


def data(out):
    jobs=records(out)
    (out/"truth").mkdir(exist_ok=True)
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        pool.map(label_group,[job for job in jobs if not (out/"truth"/f"{job[-1]['group']}.npz").exists()])
    rgb=[];windows=[];robot=[];motion=[];ticks=[];actions=[];select=[];groups=[]
    demos=0
    for _,_,paired,r in jobs:
        g=r["group"]
        with np.load(out/"truth"/f"{g}.npz") as labels:
            for kind in labels.files:
                with np.load(paired/"demonstrations"/f"{g}_{kind}.npz") as z:
                    offset=len(rgb);rgb.extend(z["frames"]);idx=z["indices"]; ys=z["actions"];rs=z["robot"]
                demos+=1
                for j,ix in enumerate(idx):
                    t=targets(kind,r["label"],j)
                    if t is None:continue
                    windows.append(ix+offset);robot.append(rs[j]);motion.append(labels[kind][j]);ticks.append(j)
                    actions.append(ys[j,[0,1,2,6]]);select.append(t);groups.append(g)
    arrays=[rgb,windows,robot,motion,ticks,actions,select]
    arrays=[torch.as_tensor(np.asarray(a),device="cuda") for a in arrays]
    return arrays, np.asarray(groups),demos


def train(out):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    arrays,groups,demos=data(out)
    rgb,index,robot,truth,ticks,act,teacher=arrays
    base=out.parent/"unified_grasp87"
    initial,params=weights(base)
    reader=load_reader(out.parent/"visual_intercept81")
    report=read(base/"fit.json")
    assert demos==report["trajectories"] and len(groups)==report["action_windows"]
    assert set(groups)==set(report["groups"])
    mean,scale=params["mean"].cuda(),params["scale"].cuda()
    n=len(groups)
    epochs=12
    order=np.array([np.random.default_rng(882100+j).permutation(n) for j in range(epochs)])
    _,group_idx,counts=np.unique(groups,return_inverse=True,return_counts=True)
    w=torch.tensor(1/counts[group_idx],device="cuda",dtype=torch.float32);w/=w.mean()
    summary=dict(trajectories=demos,groups=len(set(groups)),windows=n,epochs=epochs,batch_size=16,
                 schedule_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                 initial_reader=sha(out.parent/"visual_intercept81"/"motion.pt"),initial_head=sha(base/"policy.pt"))
    for name in ("frozen","joint"):
        directory=out/name;directory.mkdir(exist_ok=True)
        trainable=name=="joint"
        vis=copy.deepcopy(reader).cuda().requires_grad_(trainable)
        head=copy.deepcopy(initial).cuda()
        opt=torch.optim.AdamW([dict(params=head.parameters(),lr=.0002),
                               dict(params=vis.parameters(),lr=.00002)],weight_decay=.005)
        curve=[];action_grad=None
        for epoch,ids in enumerate(order):
            scores=[]
            for batch in np.array_split(ids,int(np.ceil(n/16))):
                b=torch.as_tensor(batch,device="cuda")
                unique,inv=index[b].flatten().unique(return_inverse=True)
                marks=vis.marks(rgb[unique])[inv].reshape(len(b),8,8)
                pred=vis.predict(vis.vector(marks,robot[b],ticks[b]))
                x=branch_features(marks,pred,robot[b],ticks[b])
                y=head(((x-mean)/scale).clamp(-6,6))
                act_err=(loss(y,act[b].float(),teacher[b].float())*w[b]).mean()
                geom=F.smooth_l1_loss(pred/vis.units,truth[b]/vis.units,beta=.25)
                score=act_err+.1*geom
                if trainable and action_grad is None:
                    grad=torch.autograd.grad(act_err,vis.detector[0].weight,retain_graph=True)[0]
                    action_grad=float(grad.norm());assert action_grad>0 and np.isfinite(action_grad)
                opt.zero_grad();score.backward()
                torch.nn.utils.clip_grad_norm_(list(head.parameters())+list(vis.parameters()),5.,error_if_nonfinite=True)
                opt.step();scores.append(float(act_err.detach()))
            curve.append(float(np.mean(scores)))
        state=vis.cpu().state_dict()
        changed=sum(not torch.equal(v,reader.state_dict()[k]) for k,v in state.items())
        assert (changed>0)==trainable
        torch.save(state,directory/"motion.pt")
        torch.save(dict(mean=params["mean"],scale=params["scale"],state=head.cpu().state_dict()),directory/"policy.pt")
        summary[name]=dict(action_loss=curve,action_gradient_to_detector=action_grad,changed_reader_tensors=changed,
                           reader=sha(directory/"motion.pt"),policy=sha(directory/"policy.pt"))
    write(out/"fit.json",summary)
    print("trained",demos,n,summary["joint"]["action_gradient_to_detector"],flush=True)


def trial(job):
    out,g=job
    result={}
    for k in ("frozen","joint"):
        path=out/k
        net,p=weights(path)
        reader=load_reader(path)
        def control(mode,marks,pred,robot,tick,base):
            x=features(marks,torch.from_numpy(pred),robot[0],tick)
            y=net(((x-p["mean"])/p["scale"]).clamp(-6,6)).numpy()
            return apply_action(y,base)
        r=run_case((out,out/"fresh",g,["learned_unified"]),learned_control=control,checks_dir=path/"checks",vision_reader=reader)
        result[k]=r["results"]["learned_unified"]
        with np.load(path/"checks"/f"{g}_learned_unified.npz") as z:
            stat=result[k];post=z["post"]
            assert first_event(post)==(len(post)-1,stat["caught"])
            assert len(z["actions"])==(len(post)+9)//10 and 2*len(post)==stat["ms"]
    return dict(group=g,results=result)


def evaluate(out):
    fit=read(out/"fit.json");groups=[r["group"] for r in read(out/"fresh"/"primary2000.json")]
    assert len(set(groups))==len(groups)==64
    used=set(read(out.parent/"unified_grasp87"/"fit.json")["groups"])
    used.update(r["group"] for r in read(out.parent/"visual_intercept81"/"training_manifest.json"))
    for name in ("unified_grasp87","unified_grasp86"):
        used.update(r["group"] for r in read(out.parent/name/"fresh"/"primary2000.json"))
    assert used.isdisjoint(groups)
    for k in ("frozen","joint"):
        path=out/k
        assert sha(path/"motion.pt")==fit[k]["reader"] and sha(path/"policy.pt")==fit[k]["policy"]
        (path/"checks").mkdir(exist_ok=True)
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(trial,[(out,g) for g in groups])
    write(out/"rows.json",rows)
    report={}
    for k in ("frozen","joint"):
        v=[r["results"][k] for r in rows]
        report[k]=dict(caught=sum(q["caught"] for q in v),reopened_caught=sum(q["verified_retry"] for q in v),total=len(v))
    report["rescued"]=[r["group"] for r in rows if r["results"]["joint"]["caught"] and not r["results"]["frozen"]["caught"]]
    report["lost"]=[r["group"] for r in rows if r["results"]["frozen"]["caught"] and not r["results"]["joint"]["caught"]]
    write(out/"summary.json",report);print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("stage",choices=["train","evaluate"])
    args=p.parse_args()
    (train if args.stage=="train" else evaluate)(args.out)
