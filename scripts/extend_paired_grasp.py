"""Extend the paired data with a preselected disjoint batch of train impacts."""
import argparse
from pathlib import Path

import numpy as np

from collect_paired_decisions import collect, package
from contact_trigger_expert import mp, st, write
from paired_random_releases import read
from prepare_pair_scenes import hold


def select(eligible, used, count, seed):
    candidates = sorted(set(eligible) - set(used))
    return np.random.default_rng(seed).choice(candidates, count, replace=False).tolist()


def generate(job):
    root, out, g = job
    if not (out / "holds" / f"{g}.json").is_file():
        hold((out, root, g))
    return collect(job)


def extend(out):
    runs = out.parent
    old = runs / "paired_decisions84"
    root = Path(read(old / "scenes.json")["source"])
    used = set(read(old / "scenes.json")["groups"])
    used.update(read(runs / "diverse72" / "training.json")["groups"])
    used.update(r["group"] for r in read(runs / "visual_intercept81" / "training_manifest.json"))
    for name in ("unified_grasp86", "paired200_80", "timed_intercept82", "verified_bc78", "infer906_79"):
        used.update(r["group"] for r in read(runs / name / "fresh" / "primary2000.json"))
    for name in ("pairs","checks","holds","demonstrations"):
        (out / name).mkdir(parents=True, exist_ok=True)
    manifest = out / "scenes.json"
    if not manifest.exists():
        candidates = [int(f.parent.name) for f in (root/"train").glob("8*/0.npz")
                      if (f.parent/"natural_outcome.json").is_file()]
        write(manifest,dict(seed=871211,source=str(root),groups=select(candidates,used,256,871211),
                            decision_ms=20,ball_grams=80))
    groups=read(manifest)["groups"]
    assert len(groups)==len(set(groups))==256 and used.isdisjoint(groups)
    with mp.Pool(10,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(generate,[(root,out,g) for g in groups],chunksize=1)
    package(out,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    extend(parser.parse_args().out)
