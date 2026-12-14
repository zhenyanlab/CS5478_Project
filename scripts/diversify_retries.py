"""Prefer underrepresented impact and arm-motion bins without looking at candidate outcomes."""
import argparse
from pathlib import Path

import numpy as np

from audit_retry_expansion import provenance
from expand_corrective_data import excluded, expand, read, write


def bins(c):
    s = c["strike"]
    direction = int((np.degrees(s["heading_rad"])%360)//45)
    speed = int(np.searchsorted([10.33,12.67],s["speed"]))
    vertical = int(np.searchsorted([-.025,-.01],s["z_off"]))
    lateral = int(np.searchsorted([-.012,.012],s["offset"]))
    pitch = int(np.searchsorted([-.2,0],s["elevation_rad"]))
    arm = [int(np.searchsorted(edges,v)) for edges,v in
           zip(([.13,.25],[.20,.34],[.08,.14]),c["span"])]
    return [direction*3+speed,vertical*3+lateral,pitch,*arm]


def choose(pool, examples, n, seed):
    if len(pool)<n or not examples:
        raise ValueError("Insufficient candidates or reference demonstrations")
    rng=np.random.default_rng(seed)
    candidates=np.asarray([bins(c) for c in pool])
    prior=np.asarray([bins(c) for c in examples])
    counts=[np.bincount(v,minlength=k).astype(float) for v,k in zip(prior.T,[24,9,3,3,3,3])]
    chosen=[]
    for _ in range(n):
        # A planned scene contributes a fraction of a success until evaluated.
        score=sum(w*(freq.mean()+1)/(freq[v]+1) for w,freq,v in
                  zip([2.,1.,.5,.4,.4,.4],counts,candidates.T))
        score[chosen]=-np.inf
        i=int(np.argmax(score+rng.uniform(0,.1,len(pool))))
        chosen.append(i)
        for freq,v in zip(counts,candidates[i]):
            freq[v]+=.3
    return [pool[i]["group"] for i in chosen]


def supplement(out):
    seed=911214
    n=320
    out.mkdir(exist_ok=True,parents=True)
    base=out.parent/"retry_expansion90"
    scene=read(base/"scenes.json")
    root=Path(scene["source"])
    if not (out/"scenes.json").exists():
        used=excluded(out.parent)
        for f in out.parent.glob("retry_expansion*/scenes.json"):
            used.update(read(f)["groups"])
        examples=[c for c in read(base/"impacts.json")[:512]
                  if read(base/"rows"/f"{c['group']}.json")["success"]]
        pool=[]
        for f in sorted((root/"train").glob("8*/0.npz")):
            g=int(f.parent.name)
            if g in used or not (f.parent/"natural_outcome.json").is_file():
                continue
            spec=read(f.parent/"cases.json")[0]
            if spec["status"]=="eligible" and spec["spec"]["ball_mass_kg"]==.08:
                pool.append(dict(group=g,strike=spec["spec"],span=read(f.parent/"motion.json")["span"]))
        groups=choose(pool,examples,n,seed)
        write(out/"scenes.json",dict(source=str(root),groups=groups,seed=seed,excluded=sorted(used),
              reference=[c["group"] for c in examples],decision_ms=0,ball_grams=80))
    provenance(out)
    expand(out,n,seed,10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    supplement(parser.parse_args().out)
