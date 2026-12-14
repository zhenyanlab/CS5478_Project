"""Evaluate matched policies from identical physical release states, with no expert selection."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from dagger_collect import random_release
from dagger_compare import paired
from evaluate_active_catch import (first_event,init,load,mask_motion,mp,rollout,run_policy,save_npz,score)
from motion_fit95 import metrics,MODES,SEED
from motion_targets95 import truth
from pack_position_data import digest,read,write

VARIANTS=("original",*MODES,"black_auxiliary","black_optimized")


def plan(out):
    p=out.parent
    base=p/"random_positions92"
    spec=read(base/"plan.json")
    used=set(spec["excluded"])
    for archive in (base/"verified").glob("*.zip"):
        with ZipFile(archive) as z:
            used.update(r["group"] for r in json.loads(z.read("manifest.json")))
    for job in read(p/"active93/random_plan.json")["jobs"]:
        used.update(job["groups"])
    q=read(p/"dagger94/plan.json")
    used.update(r["group"] for batch in q["rounds"] for r in batch)
    used.update(g for r in q["blind"] for g in r["groups"])
    groups=sorted(set(spec["groups"])-used)
    assert len(groups)>=480
    np.random.default_rng(SEED).shuffle(groups)
    models={m:{k:digest(path/k) for k in ("reader.pt","policy.pt","fit.json")}
            for m,path in [("original",p/"dagger94/round2")]+[(m,out/m) for m in MODES]}
    result=dict(source=spec["source"],groups=groups,seed=SEED,models=models,variants=list(VARIANTS))
    if (out/"blind_plan.json").exists():
        assert read(out/"blind_plan.json")==result
    else:
        write(out/"blind_plan.json",result)
    return result


def compare(job):
    out,root,i,g=job
    dest=out/"blind"
    marker=dest/f"{i}.json"
    skipped=dest/f"rejected_{i}_{g}.json"
    if skipped.exists():
        return None
    if marker.exists():
        row=read(marker)
        assert row["group"]==g and (dest/f"{i}.npz").exists()
        return row
    release=random_release(root,SEED,g,i%24)
    if release is None:
        write(skipped,dict(index=i,group=g))
        return None
    snaps,tick,contacts,strike,pre,approach=release
    initial=snaps[tick][0]
    assert strike["ball_mass_kg"]==.08
    arrays=dict(contacts=contacts,release_tick=tick,pre=pre,approach=approach)
    results={}
    # Only the original rollout is logged for paired motion errors. Truth is
    # computed on a copy and is never passed into a controller.
    def log(s,j,x):
        if j==0:
            arrays["raw"]=x[:120]
            arrays["truth"]=truth(s)[1]
    for key in np.random.default_rng([SEED+1,g]).permutation(VARIANTS).tolist():
        model=out.parent/"dagger94/round2" if key=="original" else out/key.removeprefix("black_")
        mode="black" if key.startswith("black_") else "network"
        cmd,post=run_policy(model,mode,snaps,tick,observe_state=log if key=="original" else None)
        stats=score(initial,cmd,post,contacts,tick)
        if stats["active"]:
            _,passive=rollout(initial,lambda s,j:mask_motion(cmd[j]),len(cmd))
            event=first_event(passive[:len(post)])
            stats["needed_motion"]=not (event and event[1])
            arrays[key+"_passive"]=passive
        arrays[key+"_actions"]=cmd
        arrays[key+"_post"]=post
        results[key]=stats
    row=dict(group=g,index=i,strike=strike,bucket=i%24,results={k:results[k] for k in VARIANTS})
    save_npz(dest/f"{i}.npz",**arrays)
    write(marker,row)
    return row


@torch.inference_mode()
def summarize(out,rows):
    assert len(rows)==len({r["group"] for r in rows})==480
    assert np.bincount([r["bucket"] for r in rows]).tolist()==[20]*24
    report={"n":len(rows)}
    flags={}
    for k in VARIANTS:
        rs=[r["results"][k] for r in rows]
        report[k]={name:sum(bool(r.get(name)) for r in rs) for name in
                   ("active","caught","double","first_open","timeout","needed_motion")}
        flags[k]=[r["active"] for r in rs]
    report["paired"]={a+"_to_"+b:paired(flags[a],flags[b]) for a,b in
                      [("original",k) for k in MODES]+[("legacy","optimized"),("direct","auxiliary"),
                        ("direct","optimized"),("auxiliary","optimized"),("legacy","auxiliary")]}
    x=[];y=[]
    for row in rows:
        with np.load(out/"blind"/f"{row['index']}.npz") as d:
            x.append(d["raw"]);y.append(d["truth"])
    raw=torch.tensor(np.stack(x))
    target=torch.tensor(np.stack(y))
    report["release_error"]={k:metrics(load(out/k)[0].predict(raw),target,torch.zeros(len(x)))["0"]
                             for k in ("legacy","optimized")}
    return report


def run(out):
    spec=plan(out)
    (out/"blind").mkdir(exist_ok=True)
    todo=list(range(480));offset=0;accepted={};rejected=[]
    with mp.Pool(14,init,(mp.Lock(),)) as pool:
        while todo:
            groups=spec["groups"][offset:offset+len(todo)]
            assert len(groups)==len(todo)
            offset+=len(todo)
            jobs=[(out,Path(spec["source"]),i,g) for i,g in zip(todo,groups)]
            todo=[]
            for job,row in zip(jobs,pool.imap(compare,jobs,chunksize=1)):
                _,_,i,g=job
                if row is None:
                    rejected.append([i,g])
                    todo.append(i)
                else:
                    accepted[i]=row
                if (len(accepted)+len(rejected))%48==0:
                    print("completed",len(accepted),"invalid releases",len(rejected),flush=True)
    rows=[accepted[i] for i in range(480)]
    report=summarize(out,rows)
    write(out/"blind_results.json",dict(summary=report,rows=rows,rejected=rejected))
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
