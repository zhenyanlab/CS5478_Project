"""Search legal pursuit branches after the first missed closing attempt, then replay winners."""
import argparse
from pathlib import Path
import numpy as np

from contact_trigger_expert import fork,mp,prefix,save_npz,st,write
from diagnose_truth_pursuit import contact_row,run_observed
from evaluate_regrasp_attempts import openings,physical_replay
from feedback_intercept import feedback
from paired_random_releases import read
from post_loss import recovery_opening
from train_binary_grasp import first_event

# Hindsight branches; the same list is used on training and evaluation cases.
AIMS=((.02,0.),(.06,0.),(.10,0.),(.06,.023),(.06,-.023),(.12,0.))


def pinch_distance(s):
    h=s.ids.hand_body
    pinch=s.data.xpos[h]+.103*s.data.xmat[h].reshape(3,3)[:,2]
    return float(np.linalg.norm(s.data.xpos[s.ids.object_body]-pinch))


def pursue(s,aim):
    horizon,axial=aim
    parameters=(horizon,32.,1.,0.,axial,.025,.025,1.,.6)
    return feedback(s,parameters,True,False)[0]


def choose_jobs(runs,split):
    ref=runs/"timed_intercept82"
    if split=="train":
        roots={r["group"]:Path(r["root"])/"train" for r in read(runs/"visual_intercept81"/"training_manifest.json")}
        rows=read(runs/"retry_expert83"/"train_baseline.json")
        return [(runs,roots[r["group"]]/str(r["group"]),r["group"],split) for r in rows
                if not r["results"]["both"]["caught"] or r["results"]["both"]["verified_retry"]]
    source=runs/"paired200_80"/"fresh" if split=="compare" else ref/"fresh"
    return [(runs,source/"test"/str(r["group"]),r["group"],split)
            for r in read(ref/"unclosed_diagnosis.json")["rows"] if r["fold"]==split]


def case(job):
    runs,folder,g,split,early=job
    dest=runs/"retry_expert83"/(split+"_early" if early else split)
    record=dest/f"{g}.json"
    if record.exists():return read(record)
    with np.load(runs/"timed_intercept82"/"checks"/f"{g}_both.npz") as z:
        old,post=z["actions"],z["post"]
    ends,snaps,*_=prefix(folder)
    initial=snaps[ends[0]][0]
    starts=np.flatnonzero(old[:,6]<0)
    row=dict(group=g,split=split,early=early,hit=False,branches=0,min_center_cm=None)
    if not len(starts):
        write(record,row);return row
    j0=1 if early else int(starts[0])
    base=fork(initial)
    addr=base.model.jnt_qposadr[base.ids.finger_jnt]
    aperture=lambda s:float(1000*s.data.qpos[addr].sum())
    winner=None
    with recovery_opening(10):
        for a in old[:j0]:st.step_legal(base,a)
        closest=float("inf")
        min_open_cm=pinch_distance(base)*100
        row["handoff_ms"]=20*j0
        row["handoff_center_cm"]=min_open_cm
        for aim in (*AIMS,None):
            b=fork(base);opened=[];lowest=aperture(b)
            for j in range(min(24,len(old)-j0)):
                if j and aperture(b)-lowest>=1.:
                    dist=pinch_distance(b)
                    closest=min(closest,dist)
                    if dist<=.14 or j<=2:
                        def closing(s,k):
                            u=pursue(s,aim) if aim is not None else old[min(j0+j+k,len(old)-1)].copy()
                            u[6]=1.
                            return u
                        caught,cmd,trace=run_observed(fork(b),closing)
                        row["branches"]+=1
                        if caught:
                            candidate=np.vstack([old[:j0],opened,cmd])
                            winner=(candidate,aim,j)
                            break
                u=pursue(b,aim) if aim is not None else old[min(j0+j,len(old)-1)].copy()
                u[6]=-1.
                opened.append(u.copy())
                recent=[]
                st.step_legal(b,u,after_substep=lambda s:recent.append(contact_row(s)))
                if first_event(recent) is not None:break
                lowest=min(lowest,aperture(b))
            if winner is not None:break
        if np.isfinite(closest):row["min_center_cm"]=closest*100
        if winner:
            actions,aim,wait=winner
            ok,replayed,trace=run_observed(fork(initial),lambda s,j:actions[j])
            assert ok and len(actions)==len(replayed)
            np.testing.assert_array_equal(actions,replayed)
            ap,gap=physical_replay(initial,actions,trace,True)
            closes,mm=openings(actions,ap)
            assert len(closes)==1 and mm[0]>=1. and actions[-1,6]==1.
            row.update(hit=True,aim=aim,wait_ticks=wait,catch_ms=2*len(trace),
                       reopened_mm=mm[0],max_gap_mm=gap,travel_changed=aim is not None)
            save_npz(dest/f"{g}.npz",actions=actions,post=trace,first_open=j0)
    write(record,row)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path);p.add_argument("split",choices=["train","compare","fresh"])
    p.add_argument("--early",action="store_true")
    a=p.parse_args();out=a.runs/"retry_expert83"
    tag=a.split+"_early" if a.early else a.split
    (out/tag).mkdir(parents=True,exist_ok=True)
    jobs=[(*job,a.early) for job in choose_jobs(a.runs,a.split)]
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        rows=list(pool.imap_unordered(case,jobs))
    rows.sort(key=lambda r:r["group"])
    write(out/(tag+"_expert.json"),rows)
    print(tag,len(rows),sum(r["hit"] for r in rows),sum(r["branches"] for r in rows),flush=True)
