"""Pair two frozen policies on new, outcome-independent airborne release states."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from contact_trigger_expert import mp, st, write
from infer_verified_readout import infer
from train_binary_grasp import first_event


def read(path):
    return json.loads(path.read_text())


def paired(job):
    weights, out, group = job
    folder = out/"fresh"/"test"/str(group)
    spec = read(folder/"cases.json")[0]["spec"]
    assert spec["ball_mass_kg"] == .08
    row = dict(group=group, speed_m_s=spec["speed"], heading_rad=spec["heading_rad"])
    for name in ("original","expanded"):
        dest = out/name
        r = infer((weights,out/"fresh",dest,group), original=name=="original")
        with np.load(dest/f"{group}.npz") as z:
            assert first_event(z["post"]) == (len(z["post"])-1,r["caught"])
            assert len(z["actions"]) == math.ceil(r["event_ms"]/20)
        row[name] = r
    write(out/"rows"/f"{group}.json",row)
    return group


def stats(rows, name):
    r = [v[name] for v in rows]
    count = sum(v["caught"] for v in r)
    later = [v for v in r if v["decisions"]>=2]
    n=len(r)
    p=count/n
    z=1.96
    denom=1+z*z/n
    mid=(p+z*z/(2*n))/denom
    width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    misses=[v["event_ms"] for v in r if not v["caught"]]
    return dict(caught=count,total=n,interval95=[mid-width,mid+width],
                reached_second=len(later),
                caught_on_first=sum(v["caught"] and v["decisions"]==1 for v in r),
                caught_on_second=sum(v["caught"] and v["decisions"]==2 for v in r),
                caught_later=sum(v["caught"] and v["decisions"]>2 for v in r),
                landing_ms_range=[min(misses),max(misses)] if misses else None,
                landing_ms_median=float(np.median(misses)) if misses else None)


def finish(out,weights,manifest):
    rows = [read(out/"rows"/f"{g}.json") for g in manifest]
    r=stats(rows,"expanded")
    v=stats(rows,"original")
    report=dict(expanded=r,original=v,
                gained=sum(row["expanded"]["caught"] and not row["original"]["caught"] for row in rows),
                lost=sum(row["original"]["caught"] and not row["expanded"]["caught"] for row in rows),
                weight_sha256=hashlib.sha256((weights/"expanded.pt").read_bytes()).hexdigest(),
                sampling=read(out/"fresh"/"natural_test_progress.json")["outcomes"])
    write(out/"summary.json",report)
    write(out/"paired.json",rows)
    root = out/"fresh"
    with ZipFile(out/"test_scenes.zip","w",compression=ZIP_DEFLATED,compresslevel=1) as bundle:
        for f in (root/"plan.json",root/"primary2000.json"):
            bundle.write(f,f.relative_to(root))
        for g in manifest:
            for name in ("0.npz","start.npz","cases.json","motion.json","natural_outcome.json"):
                f=root/"test"/str(g)/name
                bundle.write(f,f.relative_to(root))
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    root=a.out/"fresh"
    goal=read(root/"plan.json")["goal"]
    for d in ("rows","original","expanded"):
        (a.out/d).mkdir(exist_ok=True)
    used={r["group"] for r in read(a.weights/"expanded_manifest.json")}
    used.update(r["group"] for r in read(a.weights/"test_rows.json"))
    used.update(r["group"] for r in read(a.out.parent/"infer906_79"/"results.json")["rows"])
    done={int(f.stem) for f in (a.out/"rows").glob("*.json") if ".partial" not in f.name}
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        while True:
            manifest=[r["group"] for r in read(root/"natural_test_progress.json")["selected"]]
            assert len(manifest)==len(set(manifest)) and used.isdisjoint(manifest)
            todo=[g for g in manifest if g not in done]
            if todo:
                done.update(pool.imap_unordered(paired,[(a.weights,a.out,g) for g in todo]))
            if len(done)==goal and (root/"primary2000.json").exists():
                assert manifest==[r["group"] for r in read(root/"primary2000.json")]
                assert set(manifest)==done
                break
            time.sleep(2)
    finish(a.out,a.weights,manifest)
