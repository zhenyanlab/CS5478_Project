"""Randomized physical held-sphere failure catalog, before further policy training.

Uses a fixed explicit expert rescue controller, not the learned image model.
All seeds/configurations are recorded before running; successful trials are kept.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from training.sphere_rescue import episode

RANGES=dict(z=[.60,.75],radius=[.018,.028],mass=[.05,.14],friction=[.35,1.2],
            axial_offset=[-.003,.003],fault_time_s=[.5,2.],fault_duration_s=[.04,.10],
            carry_vx=[-.04,.04],carry_vy=[-.04,.04],carry_vz=[-.015,.015],
            release_fx=[-.20,.20],release_fy=[-.20,.20])


def stratified_configs(seed,count):
    """Independent shuffled strata cover each axis; not just arbitrary time seeds."""
    rng=np.random.default_rng(seed)
    values={}
    for name,(lo,hi) in RANGES.items():
        unit=(rng.permutation(count)+rng.uniform(0,1,count))/count
        values[name]=lo+(hi-lo)*unit
    result=[]
    for i in range(count):
        c={k:float(values[k][i]) for k in ("z","radius","mass","friction","axial_offset")}
        c.update(scene_id=f"stress-{seed}-{i:04d}",fault_step=int(round(values["fault_time_s"][i]/.02)),
                 fault_steps=int(np.clip(round(values["fault_duration_s"][i]/.02),2,5)),
                 carry_velocity=[float(values[k][i]) for k in ("carry_vx","carry_vy","carry_vz")],
                 release_force=[float(values[k][i]) for k in ("release_fx","release_fy")]+[0.],
                 teacher_gain=400.,teacher_open_steps=2)
        result.append(c)
    return result


def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")


def parameter_row(c):
    return dict(**{k:c[k] for k in ("z","radius","mass","friction","axial_offset")},
        fault_time_s=c["fault_step"]*.02,fault_duration_s=c["fault_steps"]*.02,
        carry_vx=c["carry_velocity"][0],carry_vy=c["carry_velocity"][1],carry_vz=c["carry_velocity"][2],
        release_fx=c["release_force"][0],release_fy=c["release_force"][1])


def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():raise FileExistsError("preserve previous catalog")
    configs=stratified_configs(args.seed,args.count)
    save(out/"manifest.json",dict(seed=args.seed,sampling="Latin-hypercube per-axis shuffled strata",ranges=RANGES,configs=configs,
         controller="fixed teacher gain400, open2 thenclose; NOT a learned visual model",
         disturbance="temporary gripper actuator opening + bounded lateral force during fault; no pose/velocity teleport"))
    reports=[]
    started=time.time()
    for cfg in configs:
        report,_,_=episode(cfg,vision=False,output=out/cfg["scene_id"])
        report["category"]="initialization_failure" if not report["initial_bilateral"] else (
            "no_valid_drop" if not report["recovery_started"] or report["fault_start_s"] is None else
            "recatch_success" if report["success"] else "recatch_failure")
        reports.append(report)
        save(out/"episodes.json",reports)
        print(json.dumps(dict(scene=cfg["scene_id"],category=report["category"],ground_samples=report["ground_samples"])),flush=True)
    categories={name:sum(r["category"]==name for r in reports) for name in
                ("initialization_failure","no_valid_drop","recatch_success","recatch_failure")}
    p_rows=[parameter_row(c) for c in configs]
    coverage={name:dict(min=min(r[name] for r in p_rows),max=max(r[name] for r in p_rows),
                       unique_values=len({r[name] for r in p_rows})) for name in RANGES}
    trajectories=[]
    for r in reports:
        path=out/r["config"]["scene_id"]/"contacts.csv"
        if not path.exists():continue
        rows=list(csv.DictReader(path.open()))
        loss=[row for row in rows if r["first_detachment_s"] is not None and float(row["t"])>=r["first_detachment_s"]]
        if len(loss)>10:
            positions=np.array([[float(row[k]) for k in ("object_x","object_y","object_z")] for row in loss[:11]])
            trajectories.append(dict(scene=r["config"]["scene_id"],first20ms_displacement=(positions[-1]-positions[0]).tolist(),
                                      trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # Predeclared selection: first three real recatch failures and first success.
    selected=[r for r in reports if r["category"]=="recatch_failure"][:3]+[r for r in reports if r["success"]][:1]
    video_records=[]
    for original in selected:
        cfg=original["config"]
        result,_,_=episode(cfg,vision=False,render=True,output=out/"videos"/cfg["scene_id"])
        assert result["success"]==original["success"]
        assert result["physics_steps"]==original["physics_steps"]
        video_records.append(dict(scene=cfg["scene_id"],success=result["success"],path=str(Path("videos")/cfg["scene_id"])))
    summary=dict(seed=args.seed,trials=len(reports),categories=categories,coverage=coverage,
                 unique_contact_traces=len({r["trace_sha256"] for r in trajectories}),trajectories=trajectories,videos=video_records,
                 elapsed_seconds=time.time()-started,
                 conclusion="randomness demonstrated within declared envelope, not a universal guarantee; no policy training in this catalog")
    save(out/"summary.json",summary)
    print(json.dumps(dict(trials=len(reports),categories=categories,unique_traces=summary["unique_contact_traces"],videos=video_records)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--seed",type=int,default=20261209)
    args=p.parse_args()
    if args.count<8:p.error("at least8 trials required for this coverage audit")
    run(args)
