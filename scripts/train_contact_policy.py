"""Fine-tune the existing width-256 policy and evaluate matched contact-trigger rollouts."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from contact_trigger_expert import consecutive_free, prefix, save_npz
from models.relational_catch import RelationalCatch, perception_loss
from moving_dataset import Monitor, carry, fork, hold_action, mp, rescue, st
from natural_impacts import FULL_ARM_CAMERA, write
from plan60 import plan_loss
from post_loss import recovery_opening
from relational61 import Sensor, fileset, load_model, sequence


def fit(dataset, source, out):
    accepted=json.loads((dataset/"acceptance.json").read_text())
    names=fileset(dataset)
    assert names==sorted(r["name"] for r in accepted["records"])
    source_ck=torch.load(source/"w256.pt",weights_only=True,map_location="cpu")
    assert source_ck["width"]==256 and source_ck["camera"]==FULL_ARM_CAMERA
    model=RelationalCatch(256)
    model.load_state_dict(source_ck["model"],strict=True)
    meta=dict(width=256,architecture="original",camera=FULL_ARM_CAMERA)
    def save_weights(folder):
        folder.mkdir(parents=True,exist_ok=True)
        tmp=folder/"w256.partial.pt"
        torch.save(dict(**meta,model=model.state_dict()),tmp)
        tmp.replace(folder/"w256.pt")
    save_weights(out/"baseline")
    stage=source_ck.get("stage")
    del source_ck
    torch.manual_seed(6801)
    model.cuda().train()
    blocks=[[] for _ in range(6)]
    offset=0
    for name in names:
        frames,ix,h,y,valid,phy,red=sequence(dataset,name)
        for block,array in zip(blocks,(frames,ix+offset,h,y,valid,np.column_stack([phy,red]))):
            block.append(array)
        offset+=len(frames)
    rgb,indices,robot,actions,valid,labels=[torch.from_numpy(np.concatenate(b)).cuda() for b in blocks]
    assert len(indices)==accepted["windows"] and len(rgb)==accepted["frames"]
    opt=torch.optim.Adafactor(model.parameters(),lr=.00015)
    def objective(idx):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred,geometry=model(rgb[indices[idx]],robot[idx])
        behavior=plan_loss(pred.float(),actions[idx],valid[idx],5)
        geometry_loss=perception_loss(geometry.float(),labels[idx,:21],labels[idx,21].bool())
        return behavior,behavior+.35*geometry_loss
    @torch.no_grad()
    def score():
        parts=[(len(idx),objective(idx)[0].item()) for idx in torch.arange(len(indices),device="cuda").split(16)]
        return sum(n*v for n,v in parts)/len(indices)
    before=score()
    for _ in range(4):
        for idx in torch.randperm(len(indices),device="cuda").split(16):
            opt.zero_grad(set_to_none=True)
            _,loss=objective(idx)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    after=score()
    assert any(not torch.equal(a.cpu(),b) for a,b in zip(model.parameters(),load_model(out/"baseline",256).parameters()))
    save_weights(out/"candidate")
    info=dict(seed=6801,width=256,source=str(source),source_stage=stage,episodes=len(names),
              windows=len(indices),epochs=4,learning_rate=.00015,training_action_loss=[before,after],
              groups=[r["group"] for r in accepted["records"]])
    write(out/"training.json",info)
    print(info,flush=True)


def strict_catch(post,prior_free,passive_fell):
    return bool(passive_fell and len(post)>=6000 and post[-6000:,3].all() and
                not post[:,1].any() and prior_free+consecutive_free(post)>=10)


@torch.inference_mode()
def rollout(model,tick,snaps,first_xyz=None,xyz_steps=1,geometry_probe=None,action_transform=None,recovery=None):
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    def capture(s,a):
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,a)
    initial,prev,_=snaps[tick]
    try:
        for t in range(tick-70,tick,10):
            s,a,_=snaps[t]
            capture(s,a)
        def policy(s,j):
            nonlocal prev
            capture(s,prev)
            x=sensor.features(record=False)
            images=torch.from_numpy(x["images"])[None]
            robot=torch.from_numpy(x["proprio"])[None]
            if geometry_probe is None:
                plan,_=model(images,robot)
            else:
                hidden,numeric=model.encode(images,robot)
                geometry=geometry_probe(s,j,hidden,model.geometry(hidden))
                plan,_=model.from_features(hidden,numeric,geometry)
            u=plan[0,0].numpy().copy()
            if first_xyz is not None and j<xyz_steps:
                u[:3]=first_xyz(model,images,robot,plan)[0].numpy()
            if action_transform is not None:
                u=action_transform(j,u)
            assert np.isfinite(u).all()
            u[3]=1 if u[3]>=0 else -1
            prev=hold_action(1)
            prev[[0,1,2,6]]=u.clip(-1,1)
            return prev
        with recovery_opening(10):
            runner=rescue if recovery is None else recovery
            ok,actions,m=runner(fork(initial),policy)
        return ok,np.asarray(actions),np.asarray(m.rows)
    finally:
        sensor.close()


def compare(job):
    test,out,group=job
    ends,snaps,observed,nominal,target,start,_=prefix(test/"test"/str(group),history=True)
    m=Monitor(nominal)
    with patch.object(mujoco,"mj_step",m):
        for j in range(start,start+100):
            st.step_legal(nominal,carry(nominal,target(j)))
            if m.ground:break
    passive=bool(m.ground or observed[:,1].any())
    results={}
    for mode,tick in zip(("immediate","delayed"),ends):
        results[mode]={}
        for variant in ("baseline","candidate"):
            if tick is None:
                results[mode][variant]=dict(caught=False,triggered=False)
                continue
            model=load_model(out/variant,256)
            ok,actions,post=rollout(model,tick,snaps)
            prior=consecutive_free(observed[:tick][::-1])
            assert ok==bool(len(post)>=6000 and post[-6000:,3].all() and not post[:,1].any())
            caught=strict_catch(post,prior,passive)
            save_npz(out/"traces"/f"{group}_{mode}_{variant}.npz",actions=actions,post=post,prior_free=prior)
            results[mode][variant]=dict(caught=caught,triggered=True,held_12s=bool(ok),
                                        free_ms=2*(prior+consecutive_free(post)))
    return dict(group=group,passive_fell=passive,results=results)


def evaluate(test,expert,out):
    previous={k:[r["group"] for r in json.loads((expert/f).read_text())["rows"]]
              for k,f in (("fast16","test_groups_test.json"),("random24","fresh24_test.json"))}
    all_groups=[r["group"] for r in json.loads((test/"primary2000.json").read_text())]
    old=previous["fast16"]+previous["random24"]
    groups=dict(**previous,unused24=[g for g in all_groups if g not in old])
    assert [len(v) for v in groups.values()]==[16,24,24] and len(set(all_groups))==64
    assert set(all_groups).isdisjoint(json.loads((out/"training.json").read_text())["groups"])
    (out/"traces").mkdir(exist_ok=True)
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(compare,[(test,out,g) for g in all_groups])
    summary={}
    for subset,ids in groups.items():
        summary[subset]={mode:{v:sum(r["results"][mode][v]["caught"] for r in rows if r["group"] in ids)
                               for v in ("baseline","candidate")} for mode in ("immediate","delayed")}
    write(out/"comparison.json",dict(groups=groups,summary=summary,records=rows))
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("dataset","source","test","expert","out"):p.add_argument(key,type=Path)
    args=p.parse_args()
    fit(args.dataset,args.source,args.out)
    evaluate(args.test,args.expert,args.out)
