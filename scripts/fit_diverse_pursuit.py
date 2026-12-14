"""Fit a linear correction to the existing geometry readout using training scenes only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import mp, st, write
from train_pursuit_feedback import train


def ridge(x,y,strength):
    center=x.mean(0)
    bias=y.mean(0)
    design=x-center
    matrix=design.T@design+strength*len(x)*torch.eye(x.shape[1],dtype=x.dtype)
    weight=torch.linalg.solve(matrix,design.T@(y-bias))
    return {"center":center,"bias":bias,"weight":weight}


def calibrate(out):
    groups=sorted(int(p.stem) for p in (out/"features").glob("*.npz"))
    assert len(groups)>=10
    valid=set(np.random.default_rng(724331).permutation(groups)[::4].tolist())
    xs,ys,masks=[],[],[]
    for g in groups:
        with np.load(out/"features"/f"{g}.npz") as z:
            xs.extend(z["x"]);ys.extend(z["y"]);masks.extend([g in valid]*len(z["x"]))
    x=torch.from_numpy(np.stack(xs)).double()
    y=torch.from_numpy(np.stack(ys)).double()
    mask=torch.tensor(masks)
    scale=y[~mask].square().mean(0).sqrt().clamp_min(.05)
    def score(delta):
        return float(((delta/scale).square()).mean())
    best_score=score(y[mask])
    scores={"unchanged":best_score}
    selected=None
    for alpha in (.0001,.001,.01,.1,1.):
        h=ridge(x[~mask],y[~mask],alpha)
        error=(x[mask]-h["center"])@h["weight"]+h["bias"]-y[mask]
        scores[str(alpha)]=score(error)
        if scores[str(alpha)] < best_score:
            selected,best_score=alpha,scores[str(alpha)]
    head=ridge(x,y,selected if selected is not None else 1.)
    if selected is None:
        head["weight"].zero_()
        head["bias"].zero_()
    torch.save({k:v.float() for k,v in head.items()},out/"geometry.pt")
    write(out/"geometry_fit.json",dict(groups=groups,validation_groups=sorted(valid),n=len(x),
                                       strength=selected,scores=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("scenes","dataset","base","out"):p.add_argument(key,type=Path)
    p.add_argument("--stage",choices=("all","translation","calibration"),default="all")
    a=p.parse_args()
    st.init(mp.Lock())
    if a.stage in ("translation","all"):
        train(a.scenes,a.dataset,a.base,a.out,extra_scenes=a.out/"train_scenes")
    if a.stage in ("calibration","all"):
        calibrate(a.out)
    trained=set(json.loads((a.out/"training.json").read_text())["groups"])
    if a.stage!="translation":
        trained.update(json.loads((a.out/"geometry_fit.json").read_text())["groups"])
    testing={r["group"] for r in json.loads((a.out/"test_scenes/primary2000.json").read_text())}
    diagnostics={r["group"] for r in json.loads((a.out.parent/"correction71/new48.json").read_text())}
    assert trained.isdisjoint(testing|diagnostics) and testing.isdisjoint(diagnostics)
