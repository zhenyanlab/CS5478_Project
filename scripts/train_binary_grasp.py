"""Optimize controller output settings with a binary airborne bilateral grasp reward."""
import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from contact_trigger_expert import consecutive_free, mp, prefix, save_npz, st, write
from fit_initial_translation import initial_xyz, load_head
from moving_dataset import Monitor
from relational61 import load_model
from train_contact_policy import rollout

# Order breaks equal-score ties deterministically, starting with the incumbent.
SETTINGS = [(1.,0.), (1.,-.4), (1.,.4), (.75,0.), (1.25,0.), (.75,-.4), (1.25,-.4)]


def first_event(rows):
    rows=np.asarray(rows)
    if not len(rows):
        return None
    event=np.flatnonzero((rows[:,1]>0) | (rows[:,3]>0))
    if not len(event):
        return None
    i=int(event[0])
    return i, bool(rows[i,3] and not rows[i,1])


def score_episode(rows):
    event=first_event(rows)
    if event is not None:
        return event[0],event[1],False
    if len(rows)<10000:
        raise ValueError("Incomplete rollout has neither a grasp nor a landing")
    return len(rows)-1,False,True


def until_event(sim, policy):
    monitor=Monitor(sim)
    actions=[]
    with patch.object(mujoco,"mj_step",monitor):
        for j in range(1000):
            a=policy(sim,j)
            actions.append(a.copy())
            begin=len(monitor.rows)
            st.step_legal(sim,a)
            outcome=first_event(monitor.rows[begin:])
            if outcome is not None:
                return outcome[1],actions,monitor
    return False,actions,monitor


def adjust(j, command, *, scale, threshold):
    result=command.copy()
    if j<6:
        result[:3]*=scale
    result[3]-=threshold
    return result


def scene(job):
    split,scenes,base,head,out,group,variants=job
    dataset_split="test" if split=="test" else "train"
    ends,snaps,observed,*_=prefix(scenes/dataset_split/str(group),history=True)
    model=load_model(base,256)
    adapter=partial(initial_xyz,params=load_head(head/"six_xyz.pt"))
    release=ends[0]
    results={}
    for mode,tick in zip(("immediate","delayed"),ends):
        assert tick is not None and release is not None
        assert consecutive_free(observed[:release][::-1])>=1
        before=observed[release:tick]
        pre_event=first_event(before)
        settings={}
        for v in variants:
            if pre_event is not None:
                rows=np.asarray(before[:pre_event[0]+1])
                actions=np.empty((0,7))
            else:
                scale,threshold=SETTINGS[v]
                transform=partial(adjust,scale=scale,threshold=threshold) if v else None
                _,actions,post=rollout(model,tick,snaps,adapter,6,action_transform=transform,recovery=until_event)
                rows=np.concatenate((before,post))
            i,caught,truncated=score_episode(rows)
            trace=out/"traces"/f"{split}_{group}_{mode}_{v}.npz"
            save_npz(trace,post=rows[:i+1],actions=actions,release_tick=release,trigger_tick=tick)
            with np.load(trace) as z:
                assert score_episode(z["post"])==(len(z["post"])-1,caught,truncated)
            settings[str(v)]=dict(reward=int(caught),before_trigger=pre_event is not None,truncated=truncated)
        results[mode]=settings
    return dict(group=group,results=results)


def counts(rows, variants):
    return {v:sum(r["results"][m][str(v)]["reward"] for r in rows for m in ("immediate","delayed")) for v in variants}


def execute(split,scenes,base,head,out,groups,variants):
    jobs=[(split,scenes,base,head,out,g,variants) for g in groups]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(scene,jobs)
    write(out/(split+".json"),rows)
    print(split,len(rows),counts(rows,variants),flush=True)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("base","head","fresh","out"):p.add_argument(key,type=Path)
    a=p.parse_args()
    (a.out/"traces").mkdir(parents=True,exist_ok=True)
    scenes=a.head/"train_scenes"
    training=json.loads((scenes/"collection.json").read_text())
    groups=[r["group"] for r in training if r["status"] in ("accepted","expert_missed")]
    rng=np.random.default_rng(740812)
    groups=list(map(int,rng.permutation(groups)))
    cuts=(groups[:20],groups[20:])
    variants=list(range(len(SETTINGS)))
    pilot=execute("pilot",scenes,a.base,a.head,a.out,cuts[0],variants)
    first=counts(pilot,variants)
    finalists=[0,*sorted(variants[1:],key=lambda v:-first[v])[:2]]
    confirm=execute("confirm",scenes,a.base,a.head,a.out,cuts[1],finalists)
    scores=counts(pilot+confirm,finalists)
    chosen=max(sorted(finalists),key=lambda v:scores[v])
    write(a.out/"selection.json",dict(settings=SETTINGS,groups=groups,pilot=first,finalists=finalists,
                                     final_counts=scores,selected=chosen,scale=SETTINGS[chosen][0],
                                     threshold=SETTINGS[chosen][1],base=str(a.base),head=str(a.head)))
    fresh=[r["group"] for r in json.loads((a.fresh/"primary2000.json").read_text())]
    assert len(fresh)==len(set(fresh))==48 and set(fresh).isdisjoint(groups)
    assert set(fresh).isdisjoint(json.loads((a.head/"training.json").read_text())["groups"])
    test=execute("test",a.fresh,a.base,a.head,a.out,fresh,sorted({0,chosen}))
    report={}
    for mode in ("immediate","delayed"):
        pairs=[(r["results"][mode]["0"]["reward"],r["results"][mode][str(chosen)]["reward"]) for r in test]
        report[mode]=dict(n=len(pairs),previous=sum(a for a,b in pairs),selected=sum(b for a,b in pairs),
                          gained=sum(b>a for a,b in pairs),lost=sum(a>b for a,b in pairs),
                          before_trigger=sum(r["results"][mode][str(chosen)]["before_trigger"] for r in test))
    write(a.out/"summary.json",report)
    print(report,flush=True)
