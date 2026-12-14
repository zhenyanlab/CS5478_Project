"""Replay the saved controller on a random test release before rendering its actual commands."""
import argparse
from pathlib import Path

import numpy as np

from collect_random_positions import history,restore
from evaluate_active_catch import init,mp,read,run_policy,score,write
from render_binary_grasp import render_trace


def render(out):
    results=read(out/"random_rows.json")
    cases=[r for r in results if r["results"]["network"]["double"]
           and r["results"]["network"]["needed_motion"] and r["results"]["network"]["first_open"]
           and not r["results"]["black"]["active"]]
    row=max(cases,key=lambda r:r["results"]["network"]["max_gap_mm"])
    g=row["group"]
    folder=Path(read(out/"random_plan.json")["source"])/"train"/str(g)
    with np.load(out/"random"/f"{row['index']}.npz") as d:
        tick=int(d["release_tick"])
        pre,approach,contacts=d["pre"],d["approach"],d["contacts"]
        snaps=history(folder,pre,approach,row["strike"],contacts,tick)
        cmd,post=d["network_actions"],d["network_trace"]
    initial=snaps[tick][0]
    stats=score(initial,cmd,post,contacts,tick)
    assert stats["double"] and stats["active"]
    assert all(row["results"]["network"][k]==v for k,v in stats.items())
    # Re-rendering inputs can perturb subpixel rounding. Keep the original trial
    # intact and report repeat inference separately from exact physical replay.
    checks=[]
    for _ in range(3):
        new_cmd,new_post=run_policy(out,"network",snaps,tick)
        repeat=score(initial,new_cmd,new_post,contacts,tick)
        same_length=cmd.shape==new_cmd.shape
        repeat["max_delta"]=float(np.abs(new_cmd-cmd).max()) if same_length else None
        repeat["same_trace"]=bool(np.array_equal(post,new_post))
        checks.append(repeat)
    write(out/"repeat_inference.json",dict(group=g,original=stats,reruns=checks))
    print(g,stats,flush=True)
    lead,_,target=restore(folder)
    render_trace(out,g,"immediate","active93",initial,tick,tick,contacts,row["strike"],post,cmd,
                 approach,lead,pre,target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    init(mp.Lock())
    render(args.out)
