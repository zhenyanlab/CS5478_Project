"""Measure cylinder entry into the finger gap and retime the recorded close in isolation."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from contact_trigger_expert import fork, mp, prefix, st, write
from diagnose_truth_pursuit import contact_row, run_observed
from evaluate_regrasp_attempts import openings, physical_replay
from jaw_replay import Jaw
from paired_random_releases import read
from post_loss import recovery_opening
from render_binary_grasp import render_verified
from train_binary_grasp import first_event


def entry_phase(samples, opened, closed, end):
    """Timestamps are integer 2 ms substeps; end is exclusive (ground or next opening)."""
    inside = [j for j in range(opened, end) if samples[j]["entry"]]
    if closed in inside:
        return "in_gap_at_command"
    before = any(j < closed for j in inside)
    after = any(j > closed for j in inside)
    if before and after:
        return "left_then_reentered"
    if before:
        return "left_before_command"
    if after:
        return "entered_after_command"
    return "never_entered_during_attempt"


def shifted_action(actions, tick, opened, close, end):
    action = actions[min(tick, len(actions) - 1)].copy()
    if opened <= tick < end:
        action[6] = 1. if tick >= close else -1.
    return action


def case(job):
    run, group = job
    ends, snaps, *_ = prefix(run/"fresh"/"test"/str(group))
    initial, previous, _ = snaps[ends[0]]
    with np.load(run/"checks"/f"{group}_learned_unified.npz") as z:
        actions, expected = z["actions"], z["post"]
    assert first_event(expected) == (len(expected)-1, False)
    sim = fork(initial)
    jaw = Jaw(sim)
    addresses = sim.model.jnt_qposadr[sim.ids.finger_jnt]
    samples, rows, aperture = [], [], []

    def sample():
        m = jaw.measure()
        left,right = jaw.pairs[0]
        d = jaw.data
        gap_center = (d.geom_xpos[left]+d.geom_xpos[right])/2
        delta = (d.geom_xpos[sim.ids.object_geom]-gap_center)*1000
        pads = st.pad_bilateral(sim)
        samples.append(dict(ms=2*len(samples),delta_world_mm=delta.tolist(),left_pad=bool(pads["nL"]),
                            right_pad=bool(pads["nR"]),**m))
        aperture.append(float(1000*sim.data.qpos[addresses].sum()))

    def step(b):
        if len(rows) < len(expected):
            rows.append(contact_row(b))
            sample()

    sample()
    with recovery_opening(10):
        for action in actions:
            st.step_legal(sim, action, after_substep=step)
    np.testing.assert_array_equal(rows, expected)
    closes, widths = openings(actions, np.array(aperture), previous=previous[6])
    attempts = []
    for close, width in zip(closes,widths):
        if width < 1:
            continue
        op = close-1
        while op and actions[op-1,6]<0:
            op-=1
        end = next((i for i in range(close+1,len(actions)) if actions[i,6]<0),len(actions))
        last = min(len(expected),10*end)
        at = 10*close
        phase=entry_phase(samples,op*10,at,last)
        earlier=[s["ms"] for s in samples[:at] if s["entry"]]
        later=[s["ms"] for s in samples[at:last] if s["entry"]]
        shrink=next((s*2 for s in range(at+1,last) if aperture[s]<aperture[at]-.1),None)
        variants=[]
        for close_at in range(op+1,end):
            if close_at == close:
                continue
            def control(b,j):
                return shifted_action(actions,j,op,close_at,end)
            with recovery_opening(10):
                caught,cmd,post=run_observed(fork(initial),control)
            genuine=False
            if caught and 10*close_at < len(post) <= 10*end and cmd[-1,6]>0:
                ap,_=physical_replay(initial,cmd,post,False)
                ix,exc=openings(cmd,ap,previous=previous[6])
                genuine=any(k==close_at and e>=1. for k,e in zip(ix,exc))
            variants.append(dict(close_ms=20*close_at,caught=bool(caught),verified_recatch=bool(genuine)))
        attempts.append(dict(open_ms=op*20,command_ms=close*20,end_ms=last*2,opened_mm=width,
                             first_shrink_ms=shrink,phase=phase,at_command=samples[at],
                             last_entry_before_ms=earlier[-1] if earlier else None,
                             first_entry_after_ms=later[0] if later else None,
                             touched_during_close=any(s["left_pad"] or s["right_pad"] for s in samples[at:last]),
                             shifts=variants))
    return dict(group=group,ground_ms=2*len(expected),attempts=attempts,samples=samples)


def diagnose(run,out):
    src=read(run/"fresh_rows.json")
    selects=[r for r in src if r["results"]["learned_unified"]["physical_reclosures"] and not r["results"]["learned_unified"]["caught"]]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(case,[(run,r["group"]) for r in selects])
    for r,old in zip(rows,selects):
        assert len(r["attempts"])==old["results"]["learned_unified"]["physical_reclosures"]
    flat=[a for r in rows for a in r["attempts"]]
    summary=dict(scenes=len(rows),attempts=len(flat),phases=dict(Counter(a["phase"] for a in flat)),
                 touched=sum(a["touched_during_close"] for a in flat),
                 variants=sum(len(a["shifts"]) for a in flat),
                 rescued=sum(any(v["verified_recatch"] for v in a["shifts"]) for a in flat))
    out.mkdir(exist_ok=True,parents=True)
    write(out/"traces.json",rows)
    write(out/"summary.json",summary)
    print(summary,flush=True)
    if rows:
        r=sorted(rows,key=lambda r:r["attempts"][0]["command_ms"])[len(rows)//2]
        g=r["group"]
        st.init(mp.Lock())
        render_verified(run/"fresh",out,g,"immediate","learned_unified",run/"checks"/f"{g}_learned_unified.npz",
                        expected_caught=False,show_retries=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path);parser.add_argument("out",type=Path)
    args=parser.parse_args();diagnose(args.run,args.out)
