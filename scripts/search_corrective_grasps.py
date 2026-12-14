"""Search for replayable corrective grasps on existing training-only impacts."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_paired_decisions import common_history, replay_demo
from contact_trigger_expert import fork, mp, prefix, st, write
from diagnose_truth_pursuit import contact_row, run_observed
from evaluate_regrasp_attempts import physical_replay, openings
from feedback_intercept import feedback
from paired_random_releases import read
from post_loss import recovery_opening
from search_second_intercepts import pinch_distance
from train_binary_grasp import first_event


def measure(actions, aperture):
    closes, widths = openings(actions, aperture, previous=1.)
    if not closes or actions[-1,6] <= 0 or min(widths) < 1:
        return None
    # A second opening only counts if the first close actually narrowed the jaws.
    shrink = []
    for close in closes[:-1]:
        next_open = close + int(np.flatnonzero(actions[close:,6] < 0)[0])
        values = aperture[10*close:10*next_open+1]
        shrink.append(float((np.maximum.accumulate(values)-values).max()))
    if any(x < 1. for x in shrink):
        return None
    return dict(close_ms=[20*i for i in closes], openings_mm=widths, missed_close_travel_mm=shrink)


def proposals(group, previous):
    rng = np.random.default_rng([891214,group])
    # Vary pursuit gain, offset along the cylinder, and when to re-aim after missing.
    for i in range(32):
        double = previous or i % 2 == 0
        delay = 1 if i < 16 else 0
        first = delay + 1 + i//4 % 2
        if not double:
            first = delay + int(rng.choice([1,1,2,3,4,5]))
        reopen = first + 1 + int(i%8==6)
        final = reopen + int(rng.choice([1,2,3]))
        look = float(rng.choice([.01,.025,.05,.085]))
        gain = float(rng.choice([14.,28.,45.,70.]))
        axis = float(rng.uniform(-.025,.025))
        match = float(rng.uniform(.55,1.6))
        yield delay, first, reopen if double else None, final, look, gain, axis, match


def trial(initial,first_cmd,params,observe=contact_row):
    delay,first,reopen,final,look,gain,axis,match=params
    sim=fork(initial)
    seq=[]
    for j in range(15):
        if j<delay:
            u=first_cmd.copy()
        else:
            correcting=reopen is not None and j>=reopen
            target=-axis*.5 if correcting else axis
            lead=.04 if correcting else look
            speed=1. if correcting else match
            cmd=(lead,gain,speed,0.,target,.025,.025,1.,.45)
            u=feedback(sim,cmd,True,False)[0]
            opening=j<first or (correcting and j<final)
            u[6]=-1. if opening else 1.
        seq.append(u.copy())
        recent=[]
        st.step_legal(sim,u,after_substep=lambda s: recent.append(observe(s)))
        event=first_event(recent)
        if event is not None:
            if event[1] and u[6]>0 and j>=(final if reopen is not None else first):
                return np.stack(seq)
            break
        if j>=3 and pinch_distance(sim)>.18:
            break
    return None


def process(job):
    out,paired,source,group,previous=job
    marker=out/"rows"/f"{group}.json"
    if marker.is_file():
        return read(marker)
    ends,snaps,*_=prefix(source/"train"/str(group),history=True)
    tick=ends[0];initial=snaps[tick][0]
    if paired is None:
        shared=snaps[tick][1].copy()
        assert shared[6]>.999
    else:
        with np.load(paired/"checks"/f"{group}_keep.npz") as z:
            shared=z["actions"][0]
    record=dict(group=group,previous=previous,success=False)
    best=None
    count=0
    choices=list(proposals(group,previous))
    if paired is None:
        choices=[choices[i+d] for i in range(8) for d in (16,0)]
    with recovery_opening(10):
        for params in choices:
            if best is not None and params[2] is None:
                continue
            count+=1
            actions=trial(initial,shared,params)
            if actions is None:
                continue
            ok,cmd,trace=run_observed(fork(initial),lambda s,j:actions[j])
            assert ok and first_event(trace)==(len(trace)-1,True)
            np.testing.assert_array_equal(cmd,actions)
            aperture,gap=physical_replay(initial,cmd,trace,True)
            stats=measure(cmd,aperture)
            if not stats or (previous and len(stats["close_ms"])<2):
                continue
            best=(cmd,trace,stats,params,gap,aperture)
            if len(stats["close_ms"])>1:
                break
    if best is not None:
        cmd,trace,stats,params,gap,aperture=best
        decision=fork(initial)
        with recovery_opening(10):
            st.step_legal(decision,cmd[0])
        common=common_history(snaps,tick,decision,cmd[0])
        dest=out/"demos"/f"{group}.npz"
        replay_demo(initial,snaps,tick,cmd,trace,dest,common,decision_step=int(paired is not None))
        np.save(out/"aperture"/f"{group}.npy",aperture)
        record.update(success=True,catch_ms=2*len(trace),shared_first=bool(params[0]),
                      max_gap_mm=gap,**stats)
    record["trials"]=count
    write(marker,record)
    return record


def run(out):
    jobs=[]
    for folder in ("paired_decisions84","paired_extension87"):
        paired=out.parent/folder
        root=Path(read(paired/"scenes.json")["source"])
        for row in read(paired/"manifest.json")["rows"]:
            if row["label"]=="neither" or row.get("retry_caught"):
                jobs.append((out,paired,root,row["group"],bool(row.get("retry_caught"))))
    assert len(set(job[3] for job in jobs))==len(jobs)==459
    for sub in ("rows","demos","aperture"):
        (out/sub).mkdir(exist_ok=True,parents=True)
    np.random.default_rng(891214).shuffle(jobs)
    with mp.Pool(10,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(process,jobs,chunksize=1)
    wins=[r for r in rows if r["success"]]
    report=dict(misses=sum(not r["previous"] for r in rows),retries=sum(r["previous"] for r in rows),
                new_scenes=sum(not r["previous"] for r in wins),demos=len(wins),
                double=sum(len(r["close_ms"])>1 for r in wins),
                shared_first=sum(r["shared_first"] and not r["previous"] for r in wins))
    write(out/"manifest.json",dict(summary=report,rows=rows))
    with ZipFile(out/"corrections.partial.zip","w") as z:
        z.write(out/"manifest.json","manifest.json")
        for r in wins:
            for name in (f"demos/{r['group']}.npz", f"aperture/{r['group']}.npy"):
                z.write(out/name,name)
    (out/"corrections.partial.zip").replace(out/"corrections.zip")
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
