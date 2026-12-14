"""Read-only evidence checks plus an acceptance report for the RGB8 sphere run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import imageio.v2 as imageio

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stress_sphere_rescue import stratified_configs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(out):
    selection=json.loads((out/"selection.json").read_text()) if (out/"selection.json").exists() else {}
    selected_dir=selection.get("model_dir","model")
    manifest=json.loads((out/"manifest.json").read_text())
    data=np.load(out/"dataset.npz",allow_pickle=False)
    sets={s:{c["scene_id"] for c in manifest[s]} for s in ("train","validation","test")}
    assert not sets["train"]&sets["validation"] and not sets["train"]&sets["test"] and not sets["validation"]&sets["test"]
    if "sampling_groups" in manifest:
        expected={s:[] for s in sets}
        retired=json.loads((out/"retired_test_reports.json").read_text())
        for group in manifest["sampling_groups"]:
            if "configs" in group:
                assert group["role"]=="retired_test_failure"
                assert group["configs"]==[r["config"] for r in retired if not r["success"]]
                configs=group["configs"]
            else:configs=stratified_configs(group["seed"],group["count"])
            configs=[{**c,**group.get("overrides",{})} for c in configs]
            expected[group["split"]].extend(configs)
        for split in sets:assert manifest[split]==expected[split]
    else:
        seeds=manifest.get("seeds",dict(train=20261221,validation=20261222,test=20261223))
        for split,seed in seeds.items():
            count=len(manifest[split])
            assert manifest[split]==[{**c,**manifest.get("config_overrides",{})} for c in stratified_configs(seed,count)]
    demos=json.loads((out/"demonstration_reports.json").read_text())
    assert len(demos)==len(manifest["train"])+len(manifest["validation"])
    for r in demos:
        if r.get("collection_role") in ("mixed","retired_test_failure"):
            actions=json.loads((out/"teacher_attempts"/r["config"]["scene_id"]/"actions.json").read_text())
            assert r["controller"]=="mixed"
            assert sum(a.get("source")=="student" for a in actions)==r["student_executions"]
            assert sum(a.get("source")=="expert" for a in actions)==r["teacher_executions"]
    visible_initial_scenes=0
    for split in ("train","validation"):
        accepted={r["config"]["scene_id"] for r in demos if r["split"]==split and r["success"]}
        assert set(data[split+"_scene"])==accepted
        frames=data[split+"_images"]
        assert frames.dtype==np.uint8 and frames.shape[1:]==(8,128,128,3)
        assert frames[:32].std()>0 and np.isfinite(data[split+"_y"]).all()
        _,indices=np.unique(data[split+"_scene"],return_index=True)
        for i in indices:
            red,green,blue=frames[i,-1].astype(float).transpose(2,0,1)
            if manifest.get("config_overrides",{}).get("object_shape")=="cylinder":
                yy,xx=np.where((green>90)&(green>red*1.5)&(green>blue*1.4))
            else:
                yy,xx=np.where((red>100)&(red>green*1.3)&(green>blue*1.5)&(red>blue*2))
            assert len(xx)>=8 and xx.min()>4 and xx.max()<123 and yy.min()>4 and yy.max()<123
            visible_initial_scenes+=1
        np.testing.assert_allclose(np.diff(data[split+"_times"],axis=1),.02,atol=1e-8,rtol=0)
    train=json.loads((out/selected_dir/"training_report.json").read_text())
    assert train["checkpoint_sha256"]==digest(out/selected_dir/"best.pt")
    assert train["dataset_sha256"]==digest(out/"dataset.npz")
    assert train["weight_change_l1"]>0 and train["checkpoint_reload_max_error"]==0
    warm_start_mse=None
    if train.get("initial_checkpoint_sha256"):
        assert train["initial_checkpoint_sha256"]==digest(out/"baseline/best.pt")
        import torch
        from models.sphere_rescue_policy import load_sphere_policy
        torch.set_num_threads(1)
        baseline,_,_=load_sphere_policy(out/"baseline/best.pt","cpu")
        vx,vy=data["validation_images"],data["validation_y"]
        with torch.inference_mode():
            total=sum(float(((baseline(torch.from_numpy(vx[i:i+32]))-torch.from_numpy(vy[i:i+32]))**2).sum())
                      for i in range(0,len(vy),32))
        warm_start_mse=total/vy.size
        np.testing.assert_allclose(warm_start_mse,train["initial_validation_mse"],atol=1e-5,rtol=1e-4)
    evaluations={};verified=0;normal_displacements=[]
    names=["test_learned_normal","test_learned_black","test_close_only_normal","test_expert_normal"]
    if (out/selected_dir/"test_learned_repeat_latest/summary.json").exists():names.append("test_learned_repeat_latest")
    entries=[(selected_dir,name) for name in names]
    if (out/"baseline/test_learned_normal/summary.json").exists():entries.append(("baseline","test_learned_normal"))
    if (out/selected_dir/"test_alternative_hold/summary.json").exists():entries.append((selected_dir,"test_alternative_hold"))
    for model_dir,name in entries:
        folder=out/model_dir/name
        reports=json.loads((folder/"episodes.json").read_text())
        summary=json.loads((folder/"summary.json").read_text())
        assert len(reports)==summary["trials"]==len(manifest["test"])
        assert {r["config"]["scene_id"] for r in reports}==sets["test"]
        assert summary["successes"]==sum(r["success"] for r in reports)
        if name.startswith("test_learned") or name=="test_alternative_hold":
            assert summary["checkpoint_sha256"]==digest(out/model_dir/"best.pt")
        for r in reports:
            expected=next(c for c in manifest["test"] if c["scene_id"]==r["config"]["scene_id"])
            for key,value in expected.items():
                if key not in ("hold_mode","hold_sample_stride"):assert r["config"][key]==value
            rows=list(csv.DictReader((folder/r["config"]["scene_id"]/"contacts.csv").open()))
            assert len(rows)==r["physics_steps"]
            np.testing.assert_allclose(np.diff([float(x["t"]) for x in rows]),.002,atol=1e-8,rtol=0)
            assert sum(int(x["ground_contacts"])>0 for x in rows)==r["ground_samples"]
            if r["controller"]=="learned" and "teacher_executions" in r:
                assert r["teacher_executions"]==0
                if r.get("hold_mode")=="visual":
                    actions=json.loads((folder/r["config"]["scene_id"]/"actions.json").read_text())
                    assert not any(a.get("source")=="hold_rule" for a in actions)
                    assert sum(a.get("source")=="learned" for a in actions)==r["student_executions"]==r["policy_steps"]
                    if r["success"]:assert r["policy_steps"]>=600
            if model_dir==selected_dir and name=="test_learned_normal" and r["first_detachment_s"] is not None:
                trace=[x for x in rows if float(x["t"])>=r["first_detachment_s"]-1e-9][:11]
                if len(trace)==11:
                    normal_displacements.append([float(trace[-1][k])-float(trace[0][k]) for k in ("object_x","object_y","object_z")])
            if r["success"]:
                assert r["initial_bilateral"] and r["recovery_started"] and r["contacts_at_recovery"]==0
                assert r["free_before_recovery_s"]>=.02-1e-9 and r["ground_samples"]==0
                assert r["continuous_bilateral_s"]>=12 and r["finite"]
                trailing=0
                for x in reversed(rows):
                    if int(x["bilateral"])!=1:break
                    trailing+=1
                assert trailing*.002>=12
            verified+=1
        evaluations[name if model_dir==selected_dir else model_dir+"_"+name]=summary
    videos=[]
    for path in (out/selected_dir).rglob("*.mp4"):
        with imageio.get_reader(str(path)) as reader:
            n=reader.count_frames()
            assert n>1 and reader.get_data(0).shape==reader.get_data(n-1).shape==(480,640,3)
            videos.append(dict(path=str(path.relative_to(out)),frames=n))
    assert videos
    result=dict(status="experiment artifacts verified; task effectiveness reported separately",training=train,selected_model_dir=selected_dir,
        evaluations=evaluations,physical_traces_verified=verified,decoded_videos=videos,
        initial_ball_visible_training_validation_scenes=visible_initial_scenes,
        independently_verified_initial_checkpoint_validation_mse=warm_start_mse,
        distinct_test_detachment_displacements_at_0_1mm=len({tuple(x) for x in np.round(np.asarray(normal_displacements)/1e-4).astype(int)}),
        demonstrated_only="simulation with contact trigger; hold mode recorded per group; no hardware or visual-only event detection",
        manifest_sha256=digest(out/"manifest.json"))
    (out/"acceptance.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(dict(verified_trials=verified,results={k:v["successes"] for k,v in evaluations.items()},videos=len(videos))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    audit(p.parse_args().out)
