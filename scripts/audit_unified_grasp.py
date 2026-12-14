import argparse
import hashlib
from pathlib import Path

import numpy as np

from contact_trigger_expert import mp, st, write
from paired_random_releases import read
from render_binary_grasp import render_verified
from train_binary_grasp import first_event


def audit(out, stage):
    run=out/("example_"+stage)
    run.mkdir(exist_ok=True)
    rows=read(out/(stage+"_rows.json"))
    fit=read(out/"fit.json")
    assert hashlib.sha256((out/"policy.pt").read_bytes()).hexdigest()==fit["sha256"]
    if stage=="fresh":
        root=out/"fresh";split="test"
        assert set(fit["groups"]).isdisjoint(r["group"] for r in rows)
    else:
        root=Path(read(out.parent/"paired_decisions84"/"scenes.json")["source"]);split="train"
    for r in rows:
        for mode,stats in r["results"].items():
            trace=(out/"previous_checks"/f"{r['group']}_learned_unified.npz" if mode=="previous_learned"
                   else out/"checks"/f"{r['group']}_{mode}.npz")
            with np.load(trace) as z:
                post,actions=z["post"],z["actions"]
                assert first_event(post)==(len(post)-1,stats["caught"])
                assert len(actions)==(len(post)+9)//10 and np.isfinite(actions).all()
                assert (np.abs(actions)<=1.00001).all() and len(post)*2==stats["ms"]
    wins=[r for r in rows if r["results"]["learned_unified"]["verified_retry"]]
    gained=[r for r in rows if r["results"]["learned_unified"]["caught"] and not r["results"]["continuous_settled"]["caught"]]
    if wins or gained:
        r=max(gained or wins,key=lambda r:(r["results"]["learned_unified"]["verified_retry"],r["results"]["learned_unified"]["ms"]))
        g=r["group"]
        st.init(mp.Lock())
        render_verified(root,run,g,"immediate","learned_unified",out/"checks"/f"{g}_learned_unified.npz",
                        show_retries=True,split=split)
    write(run/"audit.json",dict(scenes=len(rows),verified_reopened_catches=len(wins),weight_sha256=fit["sha256"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("stage",choices=["diagnostic","fresh"])
    a=p.parse_args();audit(a.out,a.stage)
