"""Independently score stored contact events and compare closure timings by collision."""
import argparse
import json
from pathlib import Path

import numpy as np

from natural_impacts import write
from train_binary_grasp import score_episode


def audit(out):
    fixed=out/"fixed_control"
    lock=json.loads((out/"locked.json").read_text())
    net=lock["proposal"]
    delay=json.loads((fixed/"locked.json").read_text())["delay_ms"]
    control=f"fixed_{delay//20}"
    rows=json.loads((out/"independent.json").read_text())
    fixed_rows={r["group"]:r["results"] for r in json.loads((fixed/"independent.json").read_text())}
    assert len(rows)==len(fixed_rows)==64
    result={}
    for mode in ("immediate","delayed"):
        samples={k:[] for k in ("old","learned","fixed")}
        for r in rows:
            group=r["group"]
            for label,name,root,report in (("old","previous",out,r["results"]),("learned",net,out,r["results"]),
                                           ("fixed",control,fixed,fixed_rows[group])):
                with np.load(root/"checks"/f"independent_{group}_{mode}_{name}.npz") as z:
                    idx,hit,timeout=score_episode(z["post"])
                    assert hit==report[mode][name]["caught"] and timeout==report[mode][name]["truncated"]
                    after=bool(len(z["actions"]))
                    first_close=np.flatnonzero(z["actions"][:,6]>0)
                    close_ms=int(first_close[0])*20 if len(first_close) else None
                    if mode=="immediate":assert int(z["trigger"])==int(z["release"])
                samples[label].append(dict(group=group,success=hit,before=hit and not after,after=hit and after,
                                           acted=after,close_ms=close_ms,timeout=timeout))
        summary={}
        for label,values in samples.items():
            old=samples["old"]
            summary[label]=dict(caught=sum(s["success"] for s in values),before=sum(s["before"] for s in values),
                                after=sum(s["after"] for s in values),acted=sum(s["acted"] for s in values),
                                immediate_close=sum(s["close_ms"]==0 for s in values),
                                gained=sum(s["success"] and not b["success"] for s,b in zip(values,old)),
                                lost=sum(not s["success"] and b["success"] for s,b in zip(values,old)),
                                timeout=sum(s["timeout"] for s in values))
        summary["learned_vs_fixed"]=dict(
            learned_only=sum(a["success"] and not b["success"] for a,b in zip(samples["learned"],samples["fixed"])),
            fixed_only=sum(b["success"] and not a["success"] for a,b in zip(samples["learned"],samples["fixed"])))
        result[mode]=summary
    write(out/"contact_audit.json",dict(n=len(rows),fixed_delay_ms=delay,policy=net,results=result))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    audit(p.parse_args().run)
