"""Package closed batches only. Store complete pre-impact checkpoints for physical replay."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,obj):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(obj,indent=2),encoding="utf-8")
    temp.replace(path)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def package(out,source,dest,jobs):
    rows=[read(out/"rows"/f"{g}.json") for g,_ in jobs]
    assert [(r["group"],r["bucket"]) for r in rows]==[tuple(j) for j in jobs]
    assert len(set(r["group"] for r in rows))==len(rows)
    wins=[r for r in rows if r["success"]]
    temp=dest.with_suffix(".partial")
    with ZipFile(temp,"w") as z:
        z.writestr("manifest.json",json.dumps(rows))
        for r in wins:
            g=r["group"]
            z.write(out/"demos"/f"{g}.npz",f"demos/{g}.npz")
            z.write(source/"train"/str(g)/"start.npz",f"start/{g}.npz")
    with ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(dest)
    return dict(name=dest.name,sha256=digest(dest),size=dest.stat().st_size,paths=len(rows),
                successes=len(wins),double=sum(len(r["close_ms"])==2 for r in wins))


def monitor(out,dest,name,target):
    dest.mkdir(parents=True,exist_ok=True)
    plan=read(out/"plan.json")
    source=Path(plan["source"])
    catalog=dest/f"{name}.json"
    index=read(catalog) if catalog.exists() else dict(target=target,parts=[],batches=0,done=False)
    assert index["target"]==target
    while not index["done"]:
        if not (out/"progress.json").is_file():
            time.sleep(5)
            continue
        p=read(out/"progress.json")
        if p["target"]!=target:
            raise ValueError("Different acquisition target")
        first=index["batches"]
        last=min(first+3,p["batches"])
        if last<first+3 and p["successes"]<target:
            time.sleep(10)
            continue
        jobs=[j for i in range(first,last) for j in read(out/"jobs"/f"{i:04}.json")]
        n=sum(part["paths"] for part in index["parts"])
        assert jobs and [g for g,_ in jobs]==plan["groups"][n:n+len(jobs)]
        part=package(out,source,dest/f"{name}_{first:03}.zip",jobs)
        index["parts"].append(part)
        index["batches"]=last
        index["done"]=last==p["batches"] and p["successes"]==target
        if index["done"]:
            assert sum(x["successes"] for x in index["parts"])==target
        write(catalog,index)
        print(part["name"],part["successes"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("name",choices=["remote","local","crossing","extra"])
    p.add_argument("target",type=int)
    a=p.parse_args()
    monitor(a.out,a.dest,a.name,a.target)
