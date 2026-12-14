"""Measure the best constant close delay from training on the same independent collisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from contact_trigger_expert import write
from train_grip_timing import evaluate


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("base","previous","run"):p.add_argument(k,type=Path)
    a=p.parse_args()
    rows=[]
    info=json.loads((a.run/"training.json").read_text())
    for g in info["groups"]:
        with np.load(a.run/"branches"/f"{g}.npz") as z:rows.extend(z["rewards"])
    totals=np.sum(rows,axis=0)
    delay=int(np.argmax(totals))
    name=f"fixed_{delay}"
    out=a.run/"fixed_control"
    (out/"checks").mkdir(parents=True,exist_ok=True)
    write(out/"locked.json",dict(delay_ms=20*delay,training_successes=totals.tolist()))
    used=set(info["groups"])|set(json.loads((a.previous/"training.json").read_text())["groups"])
    result=evaluate("independent",a.run/"fresh",a.base,a.previous,out,["previous",name],used)
    write(out/"summary.json",result)
