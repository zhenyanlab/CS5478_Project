"""Recover additional expert demonstrations from a frozen list of random training impacts."""
import argparse
import json
from pathlib import Path

import numpy as np

from natural_impacts import FULL_ARM_CAMERA, mp, render, solve, starting_state, st, test_branch, write


def recover(job):
    root,dataset,out,group,seed,budget=job
    folder=root/"train"/str(group)
    original=json.loads((folder/"natural_outcome.json").read_text())
    assert original["status"]=="expert_failed" and original["group"]==group and original["grams"]==80
    key=f"{group}_0"
    name=f"heavy61_{key}_0"
    output=dataset/"data"/(name+".npz")
    record=out/f"outcome_{group}.json"
    if record.exists():
        return json.loads(record.read_text())
    if not output.exists():
        solution=out/(key+".npz")
        if not solution.exists():
            solve((root,out,key,10,budget,"train",seed))
        if solution.exists():
            case=json.loads((folder/"cases.json").read_text())[0]
            with np.load(solution) as z:
                teacher=z["actions"]
            ready=starting_state(folder)
            example=test_branch(ready[2],ready[3],case["spec"],0,teacher)
            if example is None:
                raise RuntimeError(f"Independent physics replay failed for {key}")
            render(ready,case["spec"],example,output,name,FULL_ARM_CAMERA)
    result=dict(group=group,name=name,accepted=output.is_file())
    write(record,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("scene_root","dataset","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--count",type=int,default=64)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/"manifest.json"
    if not manifest.exists():
        failures=[]
        for p in sorted((args.scene_root/"train").glob("*/natural_outcome.json")):
            row=json.loads(p.read_text())
            if row["status"]=="expert_failed":
                failures.append(row["group"])
        if not failures:
            raise ValueError("No completed unsuccessful expert searches")
        write(manifest,dict(groups=failures[:args.count],seed=62813,budget=240))
    config=json.loads(manifest.read_text())
    jobs=[(args.scene_root,args.dataset,args.out,g,config["seed"],config["budget"]) for g in config["groups"]]
    with mp.Pool(args.workers,st.init,(mp.Lock(),)) as pool:
        results=list(pool.imap_unordered(recover,jobs))
    write(args.out/"summary.json",dict(tried=len(results),accepted=sum(r["accepted"] for r in results),results=results))
    print("Retried",len(results),"accepted",sum(r["accepted"] for r in results),flush=True)
