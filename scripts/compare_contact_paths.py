"""Paired action and position replays on held-out strikes the expert can rescue."""
import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_trigger_expert import consecutive_free, fork, hold_action, mp, prefix, recovery_opening, st, write
from controllers.recovery.action_map import AIRBORNE_V3, map_action
from feedback_intercept import feedback, search
from jaw_replay import Jaw
from moving_dataset import rescue
from train_contact_policy import strict_catch


def at(actions,j):
    return actions[j] if j<len(actions) else hold_action(1)


def trial(initial,policy,prior,passive,record=False):
    s=fork(initial)
    jaw=Jaw(s) if record else None
    rows=[]
    def step(b,j):
        a=policy(b,j)
        if record:
            measure=jaw.measure()
            d=jaw.data
            h=b.ids.hand_body
            pinch=d.xpos[h]+.103*d.xmat[h].reshape(3,3)[:,2]
            obj=d.xpos[b.ids.object_body]
            velocity=map_action(a,b.fsm.r_des,b.data.xmat[h].reshape(3,3),AIRBORNE_V3)["v_world"]
            row=dict(ms=20*j,gap_mm=1000*float(np.linalg.norm(pinch-obj)),jaw_mm=measure["gap_mm"],
                     command_grip=float(a[6]),entry=bool(measure["entry"]))
            for key,vector in (("hand",pinch),("cyl",obj),("cmd_mps",velocity)):
                row.update({key+"_"+axis:float(v) for axis,v in zip("xyz",vector)})
            rows.append(row)
        return a
    with recovery_opening(10):
        _,actions,m=rescue(s,step)
    post=np.asarray(m.rows)
    return dict(caught=strict_catch(post,prior,passive),any_bilateral=bool(post[:,3].any()),
                free_ms=2*(prior+consecutive_free(post))),np.asarray(actions),post,rows


def examine(job):
    scenes,run,out,group,mode,e,network=job
    ends,snap,observed,_,_,_,_=prefix(scenes/"test"/str(group))
    tick=ends[mode=="delayed"]
    assert tick==e["tick"]
    s=snap[tick][0]
    prior=consecutive_free(observed[:tick][::-1])
    trials,p,solution=search(s,group,240,minimum_post_free=max(0,10-prior))
    assert trials==e["trials"]
    np.testing.assert_allclose(p,e["params"],rtol=0,atol=1e-10)
    closed=False
    def expert(b,j):
        nonlocal closed
        if solution is not None:return at(solution,j)
        a,closed=feedback(b,p,closed,bool(st.pad_bilateral(b)["bilateral"]))
        return a
    passive=network["passive_fell"]
    er,ea,_,ep=trial(s,expert,prior,passive,True)
    assert er["caught"] and er["free_ms"]==2*e["free_steps"]
    with np.load(run/"traces"/f"{group}_{mode}_candidate.npz") as z:
        seq=z["actions"]
        nr,na,post,net=trial(s,lambda b,j:at(seq,j),prior,passive,True)
        np.testing.assert_array_equal(na,seq)
        np.testing.assert_array_equal(post,z["post"])
    assert nr["caught"]==network["results"][mode]["candidate"]["caught"]
    for axis in "xyz":
        assert ep[0]["hand_"+axis]==net[0]["hand_"+axis] and ep[0]["cyl_"+axis]==net[0]["cyl_"+axis]
    hybrid={}
    for label,arm,grip in (("expert_arm",ea,na),("expert_grip",na,ea)):
        def mixed(b,j):
            a=at(arm,j).copy()
            a[6]=at(grip,j)[6]
            return a
        hybrid[label]=trial(s,mixed,prior,passive)[0]
    details=dict(group=group,mode=mode,expert=er,network=nr,hybrid=hybrid,
                 expert_close_ms=next((r["ms"] for r in ep if r["command_grip"]>0),None),
                 network_close_ms=next((r["ms"] for r in net if r["command_grip"]>0),None))
    return details,[dict(group=group,mode=mode,policy=label,**r) for label,series in (("expert",ep),("network",net)) for r in series]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("scenes","experts","run","out"):p.add_argument(key,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    policy={r["group"]:r for r in json.loads((a.run/"comparison.json").read_text())["records"]}
    jobs=[]
    for path in ("test_groups_test.json","fresh24_test.json"):
        for r in json.loads((a.experts/path).read_text())["rows"]:
            for mode,e in r["results"].items():
                if e["caught"]:
                    jobs.append((a.scenes,a.run,a.out,r["group"],mode,e,policy[r["group"]]))
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        results=pool.map(examine,jobs)
    rows=[r for _,series in results for r in series]
    with (a.out/"paths.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    write(a.out/"pairs.json",[r for r,_ in results])
