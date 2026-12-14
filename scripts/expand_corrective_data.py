"""Select disjoint train releases and search for new, replayable open-close catches."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from contact_trigger_expert import mp, st, write
from extend_paired_grasp import select
from paired_random_releases import read
from search_corrective_grasps import process


def excluded(runs):
    used = set()
    for path in ("paired_decisions84/scenes.json", "paired_extension87/scenes.json",
                 "diverse72/training.json"):
        used.update(read(runs/path)["groups"])
    for path in ("visual_intercept81/training_manifest.json", "verified_bc78/expanded_manifest.json"):
        used.update(r["group"] for r in read(runs/path))
    used.update(r["group"] for r in read(runs/"retry_expert83/fit.json")["episodes"])
    for name in ("joint_policy88", "unified_grasp87", "unified_grasp86", "paired200_80",
                 "timed_intercept82", "verified_bc78", "infer906_79"):
        used.update(r["group"] for r in read(runs/name/"fresh/primary2000.json"))
    return used


def plan(out, count, seed):
    runs = out.parent
    root = Path(read(runs/"paired_decisions84/scenes.json")["source"])
    used = excluded(runs)
    for path in runs.glob("retry_expansion*/scenes.json"):
        if path.parent != out:
            used.update(read(path)["groups"])
    file = out/"scenes.json"
    if not file.exists():
        candidates = [int(f.parent.name) for f in (root/"train").glob("8*/0.npz")
                      if (f.parent/"natural_outcome.json").is_file()]
        groups = select(candidates,used,count,seed)
        write(file,dict(seed=seed,source=str(root),groups=groups,excluded=sorted(used),
                        decision_ms=0,ball_grams=80))
    spec = read(file)
    groups = spec["groups"]
    assert spec["seed"] == seed and spec["source"] == str(root)
    assert len(groups) == len(set(groups)) == count and used.isdisjoint(groups)
    return root, groups


def package(out, rows):
    wins = [r for r in rows if r["success"]]
    assert [r["group"] for r in rows] == read(out/"scenes.json")["groups"]
    report = dict(scenes=len(rows),trials=sum(r["trials"] for r in rows),demos=len(wins),
                  double=sum(len(r["close_ms"])==2 for r in wins))
    write(out/"manifest.json",dict(summary=report,rows=rows))
    staged = out/"corrections.partial.zip"
    with ZipFile(staged,"w") as z:
        for name in ("scenes.json","manifest.json"):
            z.write(out/name,name)
        for r in wins:
            for name in (f"demos/{r['group']}.npz", f"aperture/{r['group']}.npy"):
                z.write(out/name,name)
    with ZipFile(staged) as z:
        assert z.testzip() is None
    staged.replace(out/"corrections.zip")
    print(report,flush=True)


def expand(out,count,seed,workers):
    for sub in ("rows","demos","aperture"):
        (out/sub).mkdir(exist_ok=True,parents=True)
    root, groups = plan(out,count,seed)
    print("Selected",len(groups),"train scenes",flush=True)
    jobs = [(out,None,root,g,False) for g in groups]
    with mp.Pool(workers,st.init,(mp.Lock(),)) as pool:
        rows = pool.map(process,jobs,chunksize=1)
    package(out,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--count",type=int,default=1024)
    parser.add_argument("--seed",type=int,default=901214)
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    expand(args.out,args.count,args.seed,args.workers)
