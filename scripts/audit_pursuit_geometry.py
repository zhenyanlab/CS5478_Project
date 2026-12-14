"""Audit relative cylinder state and the effect of supplying its exact value."""
import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from contact_trigger_expert import consecutive_free, fork, mp, prefix, save_npz, st, write
from fit_initial_translation import initial_xyz, load_head
from models.relational_catch import geometry_target
from moving_dataset import Monitor, carry
from natural_impacts import FULL_ARM_CAMERA
from physical61 import camera, quantities
from relational61 import load_model
from summarize_pursuit_feedback import verify_trace
from train_contact_policy import rollout, strict_catch
from train_pursuit_feedback import distance_checkpoints


def errors(prediction, truth):
    delta = prediction[:,:6] - truth[:,:6]
    return [100*float(delta[:,:3].norm()), float(delta[:,3:].norm())]


def scene(job):
    task, scenes, base, previous, out, group, archive = job
    split = "train" if task=="features" else "test"
    ends,snaps,before,nominal,target,start,_=prefix(scenes/split/str(group),history=True)
    model=load_model(base,256)
    if archive:
        passive=archive["passive_fell"]
    else:
        mon=Monitor(nominal)
        with patch.object(mujoco,"mj_step",mon):
            for j in range(start,start+100):
                st.step_legal(nominal,carry(nominal,target(j)))
                if mon.ground:break
        passive=bool(mon.ground or before[:,1].any())
    rows={}
    conditions={"features":("previous",),"diagnosis":("previous","exact"),"test":("previous","diverse","calibrated")}[task]
    for index,(mode,tick) in enumerate(zip(("immediate","delayed"),ends)):
        if task=="features" and index!=int(np.random.default_rng([7202,group]).integers(2)):
            continue
        if tick is None:
            rows[mode]={v:dict(caught=False,triggered=False) for v in conditions}
            continue
        prior=consecutive_free(before[:tick][::-1])
        cam=camera(fork(snaps[tick][0]),FULL_ARM_CAMERA)
        rows[mode]={}
        for variant in conditions:
            weights=(out if variant in ("diverse","calibrated") else previous)/"six_xyz.pt"
            adapter=partial(initial_xyz,params=load_head(weights))
            log=[]
            regression=[]
            def observe(sim,j,hidden,geom):
                adjusted=geom.clone()
                latent=model.geometry[:-1](hidden)
                if variant=="calibrated":
                    correction=load_head(out/"geometry.pt")
                    adjusted[:,:6] += (latent-correction["center"])@correction["weight"]+correction["bias"]
                if j<=6 or variant=="exact":
                    phy=quantities(sim,cam,True)[0]
                    truth=geometry_target(torch.tensor(phy[None],dtype=geom.dtype))
                    if j<=6:
                        log.append(dict(ms=20*j,error=errors(adjusted,truth),
                                        relative_position_mm=100*float(truth[:,:3].norm()),
                                        relative_speed_mps=float(truth[:,3:6].norm())))
                        if task=="test" and variant=="previous":
                            weights=load_head(out/"geometry.pt")
                            alternative=geom.clone()
                            alternative[:,:6]+=(latent-weights["center"])@weights["weight"]+weights["bias"]
                            log[-1]["calibrated_same_frame"]=errors(alternative,truth)
                        if task=="features":
                            regression.append((latent[0].numpy().copy(),(truth-geom[:,:15])[0,:6].numpy().copy()))
                    if variant=="exact":
                        adjusted[:,:6]=truth[:,:6]
                return adjusted
            _,actions,post=rollout(model,tick,snaps,adapter,6,geometry_probe=observe)
            caught=strict_catch(post,prior,passive)
            if task=="features":
                x,y=map(np.stack,zip(*regression))
                save_npz(out/"features"/f"{group}.npz",x=x,y=y)
            else:
                path=out/"traces"/f"{task}_{group}_{mode}_{variant}.npz"
                save_npz(path,actions=actions,post=post,prior_free=prior)
                verify_trace(path,caught,passive)
            if archive and variant=="previous":
                old=archive["results"][mode]["first"]
                with np.load(scenes.parent/"traces"/f"{group}_{mode}_first.npz") as z:
                    assert strict_catch(z["post"],int(z["prior_free"]),passive)==old["caught"]
                    archived_gap=distance_checkpoints(snaps[tick][0],z["actions"],z["post"])["80"]
                    if old["distance_mm"]["80"] is not None:
                        np.testing.assert_allclose(archived_gap,old["distance_mm"]["80"],atol=1e-6)
            rows[mode][variant]=dict(triggered=True,caught=caught,measurements=log,
                                     distance_mm=distance_checkpoints(snaps[tick][0],actions,post))
            if archive and variant=="previous":
                rows[mode][variant]["archived_caught"]=old["caught"]
    return dict(group=group,passive_fell=passive,results=rows)


def run(task,scenes,base,previous,out,archive=None):
    if task=="features":
        groups=[r["group"] for r in json.loads((scenes/"collection.json").read_text()) if r["status"]!="no_release"]
    else:
        groups=[r["group"] for r in json.loads((scenes/"primary2000.json").read_text())]
    refs={r["group"]:r for r in json.loads(archive.read_text())} if archive else {}
    if refs:
        assert set(groups)==set(refs)
    assert len(set(groups))==len(groups)
    (out/("features" if task=="features" else "traces")).mkdir(parents=True,exist_ok=True)
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(scene,[(task,scenes,base,previous,out,g,refs.get(g)) for g in groups])
    write(out/(task+".json"),rows)
    print(task,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("features","diagnosis","test"))
    for k in ("scenes","base","previous","out"):p.add_argument(k,type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    run(a.task,a.scenes,a.base,a.previous,a.out,a.archive)
