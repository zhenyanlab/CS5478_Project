"""Aggregate successful expert and teacher-labelled mixed-policy trajectories.

Failed rollouts are preserved as diagnostic data, never labelled successful or
included in training. Previous test failures become declared development cases;
new validation and final test seeds remain separate.
"""
import argparse,json,shutil,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.sphere_rescue_policy import load_sphere_policy
from training.sphere_rescue import episode,VERSION,SPHERE_CAMERA
from scripts.stress_sphere_rescue import stratified_configs,RANGES
from scripts.train_visual_release import save,sha


def build_manifest(source_manifest,old_test_reports):
    hard=[r["config"] for r in old_test_reports if not r["success"]]
    groups=[dict(split="train",role="replay",seed=source_manifest["seeds"]["train"],count=len(source_manifest["train"])),
            dict(split="train",role="new_expert",seed=20261261,count=64),
            dict(split="train",role="mixed",seed=20261263,count=32),
            dict(split="train",role="retired_test_failure",configs=hard),
            dict(split="validation",role="new_expert",seed=20261262,count=24),
            dict(split="test",role="held_out",seed=20261264,count=32)]
    manifest=dict(version=VERSION,camera=SPHERE_CAMERA,input="eight RGB frames only",ranges=RANGES,
        sampling_groups=groups,teacher_probability=.5,mixture_seed_base=20261280,
        train=[],validation=[],test=[],roles={})
    for g in groups:
        configs=g.get("configs") if "configs" in g else stratified_configs(g["seed"],g["count"])
        manifest[g["split"]].extend(configs)
        for c in configs:
            assert c["scene_id"] not in manifest["roles"],"scene duplication/leakage"
            manifest["roles"][c["scene_id"]]=g["role"]
    assert manifest["train"][:len(source_manifest["train"])]==source_manifest["train"]
    return manifest


def collect(out,source,device):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():raise FileExistsError("preserve previous collection")
    sm=json.loads((source/"manifest.json").read_text())
    assert sm["version"]==VERSION and sm["camera"]==SPHERE_CAMERA
    old_tests=json.loads((source/"model/test_learned_normal/episodes.json").read_text())
    manifest=build_manifest(sm,old_tests)
    save(out/"manifest.json",manifest)
    checkpoint=source/"model/best.pt"
    save(out/"source_provenance.json",dict(source=str(source),manifest_sha256=sha(source/"manifest.json"),
        dataset_sha256=sha(source/"dataset.npz"),checkpoint_sha256=sha(checkpoint),
        retired_test_reports_sha256=sha(source/"model/test_learned_normal/episodes.json"),
        selection="only previous training split reused; previous test failures explicitly retired into development"))
    shutil.copy2(source/"model/test_learned_normal/episodes.json",out/"retired_test_reports.json")
    (out/"baseline").mkdir();shutil.copy2(checkpoint,out/"baseline/best.pt")
    torch.set_num_threads(1)
    _,predict,_=load_sphere_policy(checkpoint,device)
    with np.load(source/"dataset.npz",allow_pickle=False) as old:
        replay={k:old["train_"+k] for k in ("images","proprio","times","y","scene")}
    prior={r["config"]["scene_id"]:r for r in json.loads((source/"demonstration_reports.json").read_text()) if r["split"]=="train"}
    arrays={};reports=[]
    for split in ("train","validation"):
        chunks={k:[] for k in ("images","proprio","times","y","scene")}
        for i,cfg in enumerate(manifest[split]):
            sid=cfg["scene_id"];role=manifest["roles"][sid]
            dest=out/"teacher_attempts"/sid
            if role=="replay":
                report=dict(prior[sid]);assert report["config"]==cfg
                shutil.copytree(source/"teacher_attempts"/sid,dest)
                mask=replay["scene"]==sid
                part={k:v[mask] for k,v in replay.items()}
                assert bool(mask.any())==bool(report["success"])
            else:
                mixed=role in ("mixed","retired_test_failure")
                report,examples,labels=episode(cfg,"mixed" if mixed else "expert",policy=predict if mixed else None,
                    teacher_probability=manifest["teacher_probability"],mixture_seed=manifest["mixture_seed_base"]+i,
                    output=dest,vision=True)
                if examples:
                    part={k:np.stack([e[k] for e in examples]) for k in ("images","proprio","times")}
                    part.update(y=labels,scene=np.array([sid]*len(labels)))
                    assert len(labels)==len(examples)
                    np.savez_compressed(dest/"observations_and_teacher_labels.npz",**part)
                else:part={}
            report.update(split=split,collection_role=role,included_in_training=bool(report["success"] and split=="train"))
            reports.append(report);save(out/"demonstration_reports.json",reports)
            print(json.dumps(dict(scene=sid,role=role,success=report["success"],examples=len(part.get("y",[])),
                student_actions=report.get("student_executions",0))),flush=True)
            if report["success"]:
                assert len(part["y"])>0
                for k,v in part.items():chunks[k].append(v)
        if not chunks["y"]:raise RuntimeError(f"no accepted {split} data")
        arrays.update({split+"_"+k:np.concatenate(v) for k,v in chunks.items()})
    np.savez_compressed(out/"dataset.npz",**arrays)
    save(out/"dataset_summary.json",dict(version=VERSION,attempted=len(reports),accepted=sum(r["success"] for r in reports),
        train_examples=len(arrays["train_y"]),validation_examples=len(arrays["validation_y"]),dataset_sha256=sha(out/"dataset.npz"),
        roles={role:dict(attempted=sum(r["collection_role"]==role for r in reports),
            accepted=sum(r["collection_role"]==role and r["success"] for r in reports)) for role in sorted({r["collection_role"] for r in reports})},
        limitation="success-conditioned teacher labels; mixed-policy failures preserved and excluded; no privileged inputs at inference"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    a=p.parse_args();collect(a.out,a.source,a.device)
