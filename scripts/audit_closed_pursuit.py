"""Verify the binary outcomes independently of the head-selection code."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from contact_trigger_expert import mp,st,write
from render_binary_grasp import render_verified


def audit(out):
    rows=json.loads((out/"independent.json").read_text())
    report=json.loads((out/"summary.json").read_text())
    assert len(rows)==80 and len({r["group"] for r in rows})==80
    names=list(report["independent"])
    compare={name:dict(gained=[],lost=[],choices=Counter()) for name in names}
    examples=[]
    for row in rows:
        g=row["group"]
        for name,r in row["results"].items():
            path=out/"checks"/f"independent_{g}_{name}.npz"
            with np.load(path) as z:
                assert int(z["trigger"])==int(z["release"]) and len(z["actions"])
                assert (z["actions"][:,6]==1.).all()
                post=z["post"]
                floor=np.flatnonzero(post[:,1])
                bilateral=np.flatnonzero(post[:,3])
                caught=int(bool(len(bilateral) and (not len(floor) or bilateral[0]<floor[0])))
                assert caught==r["caught"] and int(z["choice"])==r["choice"]
                compare[name]["choices"][r["choice"]]+=1
                old=row["results"]["previous"]["caught"]
                if caught and not old:
                    compare[name]["gained"].append(g)
                    if name==report["proposal"]:
                        examples.append((len(post),g,path))
                if old and not caught:compare[name]["lost"].append(g)
    for name,v in compare.items():
        assert len(v["gained"])==report["independent"][name]["gained"]
        assert len(v["lost"])==report["independent"][name]["lost"]
    write(out/"paired_audit.json",compare)
    if examples:
        _,g,path=max(examples)
        render_verified(out/"fresh",out,g,"immediate",report["proposal"],path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    st.init(mp.Lock())
    audit(p.parse_args().out)
