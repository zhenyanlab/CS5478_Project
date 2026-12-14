"""Paired new-release evaluation of two DAgger iterations and continued training alone."""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from dagger_collect import random_release
from dagger_oracle import restore_random
from evaluate_active_catch import (first_event,init,mask_motion,mp,read,rollout,run_policy,
                                   save_npz,score,write)
from pack_position_data import digest


def paired(a,b):
    assert len(a)==len(b)>0
    gain=sum(bool(v) and not u for u,v in zip(a,b))
    lost=sum(bool(u) and not v for u,v in zip(a,b))
    discordant=gain+lost
    p=min(1.,2*sum(comb(discordant,i) for i in range(min(gain,lost)+1))/2**discordant)
    return dict(gained=gain,lost=lost,net=gain-lost,mcnemar_exact_p=p)


def summarize(rows):
    assert len(rows)==len({r["group"] for r in rows})
    report=dict(n=len(rows))
    for key in rows[0]["results"]:
        results=[r["results"][key] for r in rows]
        report[key]={k:sum(bool(r.get(k)) for r in results) for k in
                     ("caught","active","double","first_open","timeout","needed_motion")}
        if key!="baseline":
            report[key].update(paired([r["results"]["baseline"]["active"] for r in rows],
                                      [r["active"] for r in results]))
    report["round2_vs_control"]=paired([r["results"]["control2"]["active"] for r in rows],
                                       [r["results"]["round2"]["active"] for r in rows])
    return report


def compare(job):
    out,stage,i,spec,root=job
    dest=out/stage
    marker=dest/f"{i}.json"
    if marker.exists():
        assert (dest/f"{i}.npz").exists()
        return read(marker)
    old=out.parent/"active93"
    if stage=="same":
        snaps,tick,contacts=restore_random(old,spec)
        g=spec["group"]
        strike=spec["strike"]
        arrays=dict(contacts=contacts,release_tick=tick)
    else:
        for g in spec["groups"]:
            release=random_release(root,961214,g,spec["bucket"])
            if release:
                break
        else:
            raise RuntimeError(f"No spontaneous release in group {i}")
        snaps,tick,contacts,strike,pre,approach=release
        arrays=dict(contacts=contacts,release_tick=tick,pre=pre,approach=approach)
    initial=snaps[tick][0]
    results={}
    variants=["baseline","control2","round1","round2","black"]
    for key in np.random.default_rng([971214,g]).permutation(variants).tolist():
        model=old if key=="baseline" else out/("round2" if key=="black" else key)
        cmd,post=run_policy(model,"black" if key=="black" else "network",snaps,tick)
        stats=score(initial,cmd,post,contacts,tick)
        if stats["active"]:
            _,passive=rollout(initial,lambda s,j:mask_motion(cmd[j]),len(cmd))
            event=first_event(passive[:len(post)])
            stats["needed_motion"]=not (event and event[1])
            arrays[f"{key}_passive"]=passive
        arrays[f"{key}_actions"]=cmd
        arrays[f"{key}_post"]=post
        results[key]=stats
    result=dict(group=g,index=i,strike=strike,bucket=spec["bucket"],
                results={k:results[k] for k in variants})
    save_npz(dest/f"{i}.npz",**arrays)
    write(marker,result)
    return result


def run(out):
    plan=read(out/"plan.json")
    old=out.parent/"active93"
    models=[old,out/"round1",out/"round2",out/"control2"]
    checks={m.name:digest(m/"policy.pt") for m in models}
    assert len(set(digest(m/"reader.pt") for m in models))==1
    file=out/"frozen.json"
    if file.exists():
        assert checks==read(file)
    else:
        write(file,checks)
    with mp.Pool(14,init,(mp.Lock(),)) as pool:
        for stage,scenes in (("blind",plan["blind"]),("same",read(old/"random_rows.json"))):
            (out/stage).mkdir(exist_ok=True)
            rows=pool.map(compare,[(out,stage,i,s,Path(plan["source"])) for i,s in enumerate(scenes)],chunksize=1)
            report=summarize(rows)
            write(out/f"{stage}_results.json",dict(summary=report,rows=rows))
            print(stage,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
