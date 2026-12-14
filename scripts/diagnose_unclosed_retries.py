"""Replay never-reclosed misses at each legal close time and audit physical jaw entry."""
import argparse
from pathlib import Path

import numpy as np

from contact_trigger_expert import fork,mp,prefix,st,write
from diagnose_truth_pursuit import contact_row,run_observed
from jaw_replay import Jaw
from paired_random_releases import read
from post_loss import recovery_opening


def inspect(job):
    scene,out,group,fold=job
    with np.load(out/"checks"/f"{group}_both.npz") as z:
        actions,post=z["actions"],z["post"]
    first=int(np.flatnonzero(actions[:,6]<0)[0])
    assert first>=1 and (actions[first:,6]<0).all() and post[-1,1] and not post[:,3].any()
    ends,snaps,*_=prefix(scene/"test"/str(group))
    sim=fork(snaps[ends[0]][0])
    jaw=Jaw(sim)
    addr=sim.model.jnt_qposadr[sim.ids.finger_jnt]
    ticks=[]
    aperture=[]
    actual=[]
    geometry=[]
    def observe(s):
        if len(actual)>=len(post):return
        actual.append(contact_row(s))
        if len(actual)>10*first and not actual[-1][1]:
            geometry.append((len(actual),jaw.measure()))
    with recovery_opening(10):
        for j,a in enumerate(actions):
            if j>=first:
                ticks.append(fork(sim))
                aperture.append(1000*float(sim.data.qpos[addr].sum()))
            st.step_legal(sim,a,after_substep=observe)
        np.testing.assert_array_equal(actual,post)
        wins=[]
        for i,start in enumerate(ticks):
            j=first+i
            def forced(s,k):
                u=actions[min(j+k,len(actions)-1)].copy()
                u[6]=1.
                return u
            caught,cmd,trace=run_observed(fork(start),forced)
            if caught:
                ok,_,verified=run_observed(fork(start),lambda s,k:cmd[k])
                assert ok
                np.testing.assert_array_equal(verified,trace)
                wins.append(dict(close_ms=20*j,catch_ms=20*j+2*len(trace),open_ticks=i,
                                 opened_mm=aperture[i]-min(aperture[:i+1])))
    inside=[2*k for k,v in geometry if v["entry"]]
    clearance=[v["clearance_mm"] for k,v in geometry if v["clearance_mm"] is not None]
    return dict(group=group,fold=fold,open_ms=first*20,ground_ms=2*len(post),
                close_times_tested=len(ticks),entry_samples=len(inside),
                first_entry_ms=min(inside,default=None),last_entry_ms=max(inside,default=None),
                later_entry=any(t>=20*(first+1) for t in inside),
                min_clearance_mm=min(clearance,default=None),wins=wins)


def counts(rows):
    return dict(n=len(rows),any_entry=sum(bool(r["entry_samples"]) for r in rows),
                still_or_again_inside_after_20ms=sum(r["later_entry"] for r in rows),
                any_counterfactual_catch=sum(bool(r["wins"]) for r in rows),
                caught_after_reopening=sum(any(v["open_ticks"] and v["opened_mm"]>=1 for v in r["wins"]) for r in rows),
                retaining_closed_wins=sum(any(v["open_ticks"]==0 for v in r["wins"]) for r in rows),
                close_times_tested=sum(r["close_times_tested"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    out=p.parse_args().out
    jobs=[]
    for split,scene,n in (("compare",out.parent/"paired200_80"/"fresh",94),("fresh",out/"fresh",21)):
        selection=[r["group"] for r in read(out/(split+"_rows.json")) if not r["results"]["both"]["caught"] and r["results"]["both"]["attempts"]==1]
        assert len(selection)==n
        jobs.extend((scene,out,g,split) for g in selection)
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(inspect,jobs)
    report={fold:counts([r for r in rows if r["fold"]==fold]) for fold in ("compare","fresh")}
    write(out/"unclosed_diagnosis.json",dict(summary=report,rows=rows))
    print(report,flush=True)
