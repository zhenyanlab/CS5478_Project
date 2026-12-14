"""Split verified catches by uninterrupted airborne separation on the executed path."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from pack_position_data import digest,read,write
from sync_position_data import execute,remote_hash
from verify_position_data import check_file,first_free,first_event,spatial,summarize


def airborne_ms(contacts,post,tick):
    assert first_free(contacts)==tick
    assert first_event(post)==(len(post)-1,True)
    # The released sample at tick is real. All later samples come from the
    # chosen policy, never from the untouched closed-grip counterfactual.
    free=np.r_[True,(post[:,0]==0)&(post[:,1]==0)]
    runs=np.diff(np.r_[False,free,False].astype(int))
    return int(2*np.max(np.flatnonzero(runs<0)-np.flatnonzero(runs>0)))


def is_clear(row):
    return row["free_ms"]>=20 and row["max_gap_mm"]>=1.


def classify(dest,part):
    path=dest/part["name"]
    assert digest(path)==part["sha256"]
    records=[]
    with ZipFile(path) as z:
        for r in json.loads(z.read("manifest.json")):
            if not r["success"]:
                continue
            g=r["group"]
            with np.load(BytesIO(z.read(f"demos/{g}.npz"))) as d:
                ms=airborne_ms(d["contacts"],d["post"],r["release_tick"])
                records.append(dict(group=g,free_ms=ms))
    assert len(records)==part["successes"]
    return records


def upload(path):
    host="cs5478"
    base="D:/CS5478_Data/runs/random_positions92/verified"
    target=f"{base}/{path.name}"
    for attempt in range(3):
        try:
            execute("scp",str(path),f"{host}:{target}.upload")
            assert remote_hash(host,target+".upload")==digest(path)
            execute("ssh",host,"cd /d F:\\CS5478_Project && .venv\\Scripts\\python.exe -c "
                    f'''"from pathlib import Path; Path('{target}.upload').replace('{target}')"''')
            return
        except Exception:
            if attempt==2:
                raise
            time.sleep(5)


def refresh(dest,work):
    names=("local","remote","crossing","extra")
    index={}
    work.mkdir(exist_ok=True)
    while True:
        done=True
        for side in names:
            catalog=dest/f"{side}.json"
            if not catalog.exists():
                done=False
                continue
            parts=read(catalog)
            done=done and parts["done"]
            for part in parts["parts"]:
                name=part["name"]
                if name in index:
                    assert index[name]["sha256"]==part["sha256"]
                    continue
                checkpoint=work/f"{name}.json"
                if checkpoint.is_file():
                    saved=read(checkpoint)
                    assert saved["sha256"]==digest(dest/name)==part["sha256"]
                else:
                    saved=dict(sha256=part["sha256"],flight=classify(dest,part))
                    if side in ("crossing","extra"):
                        saved["rows"]=check_file(dest/name,part)
                        upload(dest/name)
                    write(checkpoint,saved)
                index[name]=saved
                print(name,len(saved["flight"]),flush=True)
        if done and (dest/"audit.json").exists():
            break
        time.sleep(10)
    return index


def finalize(dest,work):
    index=refresh(dest,work)
    previous=set(read(work.parent/"source_plan.json")["excluded"])
    checked={r["group"]:r for r in read(dest/"training_index.json")}
    all_rows=[]
    for name in sorted(index):
        saved=index[name]
        flight={v["group"]:v["free_ms"] for v in saved["flight"]}
        if "rows" in saved:
            rows=saved["rows"]
        else:
            with ZipFile(dest/name) as z:
                rows=json.loads(z.read("manifest.json"))
            rows=[checked[r["group"]] if r["success"] else r for r in rows]
        for r in rows:
            if r["success"]:
                r.update(shard=name,free_ms=flight[r["group"]])
        all_rows.extend(rows)
    summary=summarize(all_rows,previous,468)
    wins=[r for r in all_rows if r["success"]]
    strict=[r for r in wins if is_clear(r)]
    short=[r for r in wins if not is_clear(r)]
    assert len(strict)>10000
    assert all(r["free_ms"]>=2 for r in wins)
    summary["strict"]=dict(scenes=len(strict),windows=sum(r["steps"] for r in strict),
                           double=sum(len(r["close_ms"])==2 for r in strict),separate=len(short),
                           below_20ms=sum(r["free_ms"]<20 for r in wins),
                           below_1mm=sum(r["max_gap_mm"]<1. for r in wins),
                           by_bucket=[sum(r["bucket"]==b for r in strict) for b in range(24)],
                           median_free_ms=float(np.median([r["free_ms"] for r in strict])),
                           median_catch_ms=float(np.median([r["catch_ms"] for r in strict])),
                           median_max_gap_mm=float(np.median([r["max_gap_mm"] for r in strict])),
                           xyz=spatial(strict))
    summary["shards"]=len(index)
    summary["size_bytes"]=sum((dest/name).stat().st_size for name in index)
    summary["crossing"]=sum(bool(r.get("crossing")) for r in wins)
    summary["strict_crossing"]=sum(bool(r.get("crossing")) for r in strict)
    base=read(dest/"audit.json")
    total=base["cumulative"]
    for key in ("records","scenes","retries","retry_scenes"):
        total[key]+=len(wins)-base["successes"]
    total["double"]+=summary["double"]-base["double"]
    summary["overall_before_strict_filter"]=total
    write(dest/"strict_training.json",strict)
    write(dest/"brief_or_close.json",short)
    write(dest/"summary.json",summary)
    for name in ("crossing.json","extra.json","strict_training.json","brief_or_close.json","summary.json"):
        upload(dest/name)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("work",type=Path)
    args=p.parse_args()
    finalize(args.dest,args.work)
