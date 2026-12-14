"""Swap only the six visual motion estimates while replaying each failed grasp."""
import argparse
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import mp, st, write
from evaluate_timed_intercept import run_case
from learn_unified_grasp import features, apply_action, weights
from paired_random_releases import read
from physical61 import camera, quantities
from run_visual_intercept import FULL_ARM_CAMERA


def substitute(pred, truth, condition):
    if condition not in ("visual","position","velocity","both"):
        raise ValueError(condition)
    values=pred.copy()
    if condition in ("position","both"):
        values[:3]=truth[:3]
    if condition in ("velocity","both"):
        values[3:]=truth[3:]
    return values


def scene(job):
    run,out,record=job
    group=record["group"]
    model,params=weights(run)
    name=f"{group}_learned_unified.npz"
    with np.load(run/"checks"/name) as archive:
        recorded=archive["actions"]
        recorded_post=archive["post"]
    def control(mode,marks,pred,robot,tick,base):
        if variant=="archive":
            return recorded[tick].copy()
        x=features(marks,torch.from_numpy(pred),robot[0],tick)
        y=model(((x-params["mean"])/params["scale"]).clamp(-6,6)).numpy()
        return apply_action(y,base)
    results={}
    logged=[]
    for variant in ("archive","visual","position","velocity","both"):
        view=None
        def measurement(sim,tick,pred):
            nonlocal view
            if view is None:
                view=camera(sim,FULL_ARM_CAMERA)
            q,_=quantities(sim,view,True)
            truth=np.r_[q[6:9]-q[:3],q[9:12]]
            if variant=="archive":
                logged.append(dict(ms=20*tick,estimated=pred.tolist(),truth=truth.tolist()))
            return pred if variant=="archive" else substitute(pred,truth,variant)
        dest=out/variant
        result=run_case((run,run/"fresh",group,["learned_unified"]),learned_control=control,
                        checks_dir=dest,diagnostic_motion=measurement)["results"]["learned_unified"]
        results[variant]=result
        if variant=="archive":
            with np.load(dest/name) as replay:
                np.testing.assert_array_equal(replay["post"],recorded_post)
                np.testing.assert_array_equal(replay["actions"],recorded)
        if variant=="visual":
            with np.load(dest/name) as repeat,np.load(run/"checks"/name) as archived:
                np.testing.assert_array_equal(repeat["actions"][:,6],archived["actions"][:,6])
                assert not result["caught"]
                result["landing_difference_ms"]=result["ms"]-record["ground_ms"]
    return dict(group=group,opening_ms=record["attempts"][0]["open_ms"],
                closing_ms=record["attempts"][0]["command_ms"],results=results,observations=logged)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path)
    run=p.parse_args().run;out=run/"vision_diagnosis"
    conditions=("archive","visual","position","velocity","both")
    for v in conditions:
        (out/v).mkdir(parents=True,exist_ok=True)
    records=read(run/"geometry"/"traces.json")
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(scene,[(run,out,r) for r in records])
    report={v:dict(caught=sum(r["results"][v]["caught"] for r in rows),
                   reopened=sum(r["results"][v]["verified_retry"] for r in rows)) for v in conditions}
    for event in ("opening_ms","closing_ms"):
        observations=[r["observations"][r[event]//20] for r in rows]
        diffs=np.array([np.array(o["estimated"])-o["truth"] for o in observations])
        report[event]=dict(horizontal_position_error_median_mm=1000*float(np.median(np.linalg.norm(diffs[:,:2],axis=1))),
                           horizontal_speed_vector_error_median_mps=float(np.median(np.linalg.norm(diffs[:,3:5],axis=1))))
    write(out/"rows.json",rows);write(out/"report.json",report);print(report,flush=True)
