"""Measure what continued closure alone and the first motion command can explain."""
import argparse
import time
from pathlib import Path

import numpy as np

from contact_trigger_expert import fork, mp, prefix, st, write
from diagnose_truth_pursuit import run_observed
from impact_retry import hold_action
from paired_random_releases import read


def control(job):
    out, row = job
    g = row["group"]
    ends, snaps, obs, *_ = prefix(out/"fresh"/"test"/str(g))
    assert not obs[ends[0]-1,:2].any()
    start = snaps[ends[0]][0]
    with np.load(out/"expanded"/f"{g}.npz") as z:
        commands, post = z["actions"], z["post"]
    expected=row["expanded"]
    assert len(commands)==expected["decisions"] and np.all(commands[:,6]==1)
    neutral=hold_action(1)
    assert np.array_equal(neutral[:6],np.zeros(6)) and neutral[6]==1
    idle, _, neutral_post = run_observed(fork(start),lambda s,j: neutral)
    repeat = None
    if expected["caught"] and len(commands)>1:
        repeat, _, _ = run_observed(fork(start),lambda s,j: commands[0])
    data=dict(group=g,network=expected["caught"],steps=len(commands),ms=2*len(post),
              zero_translation=idle, zero_event_ms=2*len(neutral_post),repeat_first=repeat)
    write(out/"controls"/f"{g}.json",data)
    return g


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    out=p.parse_args().out
    dest=out/"controls"
    dest.mkdir(exist_ok=True)
    n=read(out/"fresh"/"plan.json")["goal"]
    seen={int(f.stem) for f in dest.glob("*.json") if ".partial" not in f.name}
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        while len(seen)<n:
            rows=[read(f) for f in (out/"rows").glob("*.json") if ".partial" not in f.name and int(f.stem) not in seen]
            if rows:
                seen.update(pool.imap_unordered(control,[(out,r) for r in rows]))
            else:
                time.sleep(2)
    records=[read(dest/f"{g}.json") for g in sorted(seen)]
    assert len(records)==n
    report=dict(total=n,both=sum(r["network"] and r["zero_translation"] for r in records),
                network_only=sum(r["network"] and not r["zero_translation"] for r in records),
                neutral_only=sum(r["zero_translation"] and not r["network"] for r in records),
                neither=sum(not r["zero_translation"] and not r["network"] for r in records),
                repeat_experiments=sum(r["repeat_first"] is not None for r in records),
                later_action_required_vs_repeat=sum(r["repeat_first"] is False for r in records))
    write(out/"controls.json",dict(summary=report,rows=records))
    print(report,flush=True)
