"""One fresh transport path and one random strike per trial, including test trials."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from brake_intercept import solve
from collect_heavy61 import starting_state, test_branch, render, FULL_ARM_CAMERA
from moving_dataset import st, mp
from wide_impacts import run


def group_id(split, index):
    return 800001 + 4*index if split == "train" else 2400002 + 4*index


def write(path, value):
    tmp=path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def episode(job):
    root,dataset,split,index,seed=job
    group=group_id(split,index)
    folder=root/split/str(group)
    done=folder/"natural_outcome.json"
    if done.exists():
        return json.loads(done.read_text())
    run((root,group,1,seed,True,"heavy",split,"natural"))
    result=dict(group=group,id=0,grams=80)
    if not json.loads((folder/"motion.json").read_text())["valid"]:
        status="unstable_transport"
    else:
        case=json.loads((folder/"cases.json").read_text())[0]
        status=case["status"]
        if status=="eligible" and split=="train":
            key=f"{group}_0"
            name=f"heavy61_{key}_0"
            output=dataset/"data"/(name+".npz")
            if not output.exists():
                solution=root/"solutions"/(key+".npz")
                if not solution.exists():
                    solve((root,root/"solutions",key,10,80))
                if solution.exists():
                    with np.load(solution) as z:
                        teacher=z["actions"]
                    ready=starting_state(folder)
                    example=test_branch(ready[2],ready[3],case["spec"],0,teacher)
                    if example is None:
                        raise ValueError(f"Expert replay disagreed for {key}")
                    render(ready,case["spec"],example,output,name,FULL_ARM_CAMERA)
            status="demonstration" if output.exists() else "expert_failed"
    result["status"]=status
    write(done,result)
    return result


def collect(root,dataset,split,goal,workers):
    root.mkdir(exist_ok=True,parents=True)
    if split=="test" and not (root/"plan.json").exists():
        write(root/"plan.json",dict(seed=912607,ball_mass_kg=.08))
    seed=json.loads((root/"plan.json").read_text())["seed"]
    if split=="train" and json.loads((dataset/"camera.json").read_text())!=FULL_ARM_CAMERA:
        raise ValueError("Unexpected training camera")
    marker=root/f"natural_{split}_progress.json"
    state=json.loads(marker.read_text()) if marker.exists() else dict(next_index=0,outcomes={},selected=[])
    with mp.Pool(workers,st.init,(mp.Lock(),)) as pool:
        while True:
            if split=="train":
                total=sum(1 for p in (dataset/"data").glob("heavy*.npz") if ".partial" not in p.name)
            else:
                total=len(state["selected"])
            if total>=goal:
                break
            start=state["next_index"]
            size=min(workers,goal-total)
            jobs=[(root,dataset,split,i,seed) for i in range(start,start+size)]
            outcomes=Counter(state["outcomes"])
            for row in pool.map(episode,jobs):
                outcomes[row["status"]]+=1
                if split=="test" and row["status"]=="eligible":
                    state["selected"].append({k:row[k] for k in ("group","id","grams")})
            state.update(next_index=start+size,outcomes=dict(outcomes))
            write(marker,state)
            print(split,state["next_index"],state["outcomes"],flush=True)
    if split=="test":
        write(root/"primary2000.json",state["selected"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=("train","test"))
    ap.add_argument("scene_root",type=Path)
    ap.add_argument("dataset",type=Path)
    ap.add_argument("goal",type=int)
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    collect(args.scene_root,args.dataset,args.split,args.goal,args.workers)
