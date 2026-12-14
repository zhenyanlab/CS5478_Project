"""Paired read-only instrumentation of one late-slip failure and expert success."""
import argparse,csv,hashlib,json,shutil,sys
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.sphere_rescue import episode
from envs.step_legal import step_legal
from models.sphere_rescue_policy import load_sphere_policy


def analyze(out,diagnostic_dir="grasp_diagnostic"):
    if Path(diagnostic_dir).name!=diagnostic_dir:raise ValueError("diagnostic directory must be a leaf name")
    model_dir=json.loads((out/"selection.json").read_text())["model_dir"]
    normal=json.loads((out/model_dir/"test_learned_normal/episodes.json").read_text())
    experts={r["config"]["scene_id"]:r for r in json.loads((out/model_dir/"test_expert_normal/episodes.json").read_text())}
    original=next(r for r in normal if not r["success"] and r["stable_grasp_s"] is not None and experts[r["config"]["scene_id"]]["success"])
    cfg=original["config"]
    dest=out/diagnostic_dir
    if dest.exists():raise FileExistsError("preserve diagnostic")
    dest.mkdir();shutil.copy2(__file__,dest/"analysis_source.py")
    torch.set_num_threads(1)
    _,predict,_=load_sphere_policy(out/model_dir/"best.pt","cuda")
    result=dict(scene=cfg["scene_id"],selection="first late-slip model failure whose expert succeeds",comparisons={})
    for controller in ("learned","expert"):
        records=[]
        def observe_step(sim,action):
            returned=step_legal(sim,action)
            hand=sim.ids.hand_body;obj=sim.ids.object_body
            rh=sim.data.xmat[hand].reshape(3,3)
            rel=rh.T@(sim.data.xpos[obj]-sim.data.xpos[hand])
            force={sim.ids.left_body:0.,sim.ids.right_body:0.}
            for i in range(sim.data.ncon):
                contact=sim.data.contact[i]
                bodies=[int(sim.model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2)]
                if obj not in bodies:continue
                other=bodies[1] if bodies[0]==obj else bodies[0]
                if other in force:
                    f=np.zeros(6);mujoco.mj_contactForce(sim.model,sim.data,i,f);force[other]+=float(f[0])
            records.append(dict(time=float(sim.data.time),rel_x=float(rel[0]),rel_y=float(rel[1]),rel_z=float(rel[2]),
                tangent_offset_m=float(np.linalg.norm([rel[0],rel[2]-.103])),
                left_normal_force_N=force[sim.ids.left_body],right_normal_force_N=force[sim.ids.right_body]))
            return returned
        with patch("training.sphere_rescue.step_legal",observe_step):
            report,_,_=episode(cfg,controller,policy=predict if controller=="learned" else None,
                vision=controller=="learned",output=dest/controller)
        reference=original if controller=="learned" else experts[cfg["scene_id"]]
        assert report["success"]==reference["success"] and report["physics_steps"]==reference["physics_steps"]
        a=list(csv.DictReader((out/model_dir/f"test_{controller}_normal"/cfg["scene_id"]/"contacts.csv").open()))
        b=list(csv.DictReader((dest/controller/"contacts.csv").open()))
        for key in ("t","object_x","object_y","object_z","bilateral","ground_contacts"):
            np.testing.assert_allclose([float(x[key]) for x in a],[float(x[key]) for x in b],atol=1e-8,rtol=0)
        for record in records:record["time"]-=report["simulation_start_time"]
        with (dest/controller/"grasp_measurements.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        stable=report["stable_grasp_s"]
        at=lambda t:min(records,key=lambda r:abs(r["time"]-t))
        result["comparisons"][controller]=dict(success=report["success"],stable_time_s=stable,
            at_first_stable=at(stable),one_second_later=at(stable+1) if records[-1]["time"]>=stable+1-.001 else None,
            episode_end_time_s=records[-1]["time"],final=records[-1],
            replay_matches_original=True)
    result["caveat"]="observational paired case; center offsets and forces do not isolate a single causal mechanism"
    (dest/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--diagnostic-dir",default="grasp_diagnostic")
    a=p.parse_args();analyze(a.out,a.diagnostic_dir)
