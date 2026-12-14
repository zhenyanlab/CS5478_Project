"""Train and evaluate RGB8 rescue of a held sphere after a random-time grip fault."""
import argparse,json,sys,time
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from training.sphere_rescue import episode,VERSION,SPHERE_CAMERA
from scripts.stress_sphere_rescue import stratified_configs,RANGES
from scripts.train_visual_release import save,sha,train as train_common


def generate(args):
    out=args.out
    if (out/"manifest.json").exists():raise FileExistsError("use a new experiment directory")
    manifest=dict(version=VERSION,camera=SPHERE_CAMERA,input="eight RGB frames only",
        sampling="independent Latin-hypercube splits; successful teacher demonstrations only; evaluation keeps every trial",
        ranges=RANGES,seeds=dict(train=args.seed_base,validation=args.seed_base+1,test=args.seed_base+2),
        train=stratified_configs(args.seed_base,args.train_count),
        validation=stratified_configs(args.seed_base+1,args.validation_count),test=stratified_configs(args.seed_base+2,args.test_count))
    save(out/"manifest.json",manifest)
    source=getattr(args,"teacher_source",None)
    if source is not None:
        old=json.loads((source/"manifest.json").read_text())
        assert old["version"]==manifest["version"],"cannot reuse attempts from different environment versions"
        for split in ("train","validation","test"):
            assert old[split]==manifest[split],"cannot reuse different physics configurations"
        save(out/"teacher_source.json",dict(path=str(source),manifest_sha256=sha(source/"manifest.json"),
            reason="fixed camera framing; physical trials unchanged; successful trajectories re-rendered"))
    arrays={};reports=[]
    for split in ("train","validation"):
        images,proprio,times,labels,scenes=[],[],[],[],[]
        for cfg in manifest[split]:
            if source is None:
                report,_,_=episode(cfg,vision=False,output=out/"teacher_attempts"/cfg["scene_id"])
            else:
                prior=source/"teacher_attempts"/cfg["scene_id"]
                report=json.loads((prior/"report.json").read_text())
                assert report["config"]==cfg
                shutil.copytree(prior,out/"teacher_attempts"/cfg["scene_id"])
            report["split"]=split;reports.append(report)
            save(out/"demonstration_reports.json",reports)
            print(json.dumps(dict(scene=cfg["scene_id"],success=report["success"],reaction=report["reaction_delay_s"],stable=report["rescue_to_stable_grasp_s"])),flush=True)
            if report["success"]:
                replay,examples,y=episode(cfg)
                assert replay["success"] and replay["physics_steps"]==report["physics_steps"]
                assert len(examples)==len(y)
                images.extend(e["images"] for e in examples);proprio.extend(e["proprio"] for e in examples)
                times.extend(e["times"] for e in examples);labels.extend(y);scenes.extend([cfg["scene_id"]]*len(y))
                if not (out/"eight_frames.png").exists():
                    from PIL import Image
                    Image.fromarray(np.concatenate(examples[0]["images"],axis=1)).save(out/"eight_frames.png")
        if not labels:raise RuntimeError(f"no successful {split} expert data")
        arrays.update({split+"_images":np.stack(images),split+"_proprio":np.stack(proprio),split+"_times":np.stack(times),
                       split+"_y":np.stack(labels),split+"_scene":np.array(scenes)})
    np.savez_compressed(out/"dataset.npz",**arrays)
    save(out/"dataset_summary.json",dict(version=VERSION,attempted=len(reports),accepted=sum(r["success"] for r in reports),
         train_examples=len(arrays["train_y"]),validation_examples=len(arrays["validation_y"]),dataset_sha256=sha(out/"dataset.npz"),
         splits={split:dict(attempted=sum(r["split"]==split for r in reports),
             accepted=sum(r["split"]==split and r["success"] for r in reports)) for split in ("train","validation")},
         limitation="success-conditioned demonstrations cover only a subset of the random envelope; no guarantee of generalization"))


def train(args):
    from models.sphere_rescue_policy import SphereRescuePolicy,load_sphere_policy,VERSION as POLICY_VERSION
    train_common(args,model_class=SphereRescuePolicy,loader=load_sphere_policy,version=POLICY_VERSION,camera=SPHERE_CAMERA)


def evaluate(args):
    import torch
    from models.sphere_rescue_policy import load_sphere_policy
    torch.set_num_threads(1)
    path=args.out/args.model_dir/"best.pt"
    predict=None
    if args.controller=="learned":_,predict,_=load_sphere_policy(path,args.device)
    configs=json.loads((args.out/"manifest.json").read_text())[args.split]
    dest=args.out/args.model_dir/f"{args.split}_{args.controller}_{args.image_mode}"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"summary.json").exists():raise FileExistsError("evaluation already preserved")
    reports=[];timings=[]
    def timed(features):
        t=time.perf_counter();result=predict(features);timings.append((time.perf_counter()-t)*1000);return result
    for i,cfg in enumerate(configs):
        report,_,_=episode(cfg,args.controller,policy=timed if predict else None,output=dest/cfg["scene_id"],
                           image_mode=args.image_mode,render=args.render and i==0,vision=args.controller=="learned")
        reports.append(report);save(dest/"episodes.json",reports)
        print(json.dumps(dict(scene=cfg["scene_id"],success=report["success"],reaction=report["reaction_delay_s"],stable=report["rescue_to_stable_grasp_s"])),flush=True)
    successes=[r for r in reports if r["success"]]
    summary=dict(version=VERSION,split=args.split,controller=args.controller,image_mode=args.image_mode,
        successes=len(successes),trials=len(reports),checkpoint_sha256=sha(path) if predict else None,
        reaction_ms_range=[min(r["reaction_delay_s"] for r in successes)*1000,max(r["reaction_delay_s"] for r in successes)*1000] if successes else None,
        rescue_to_stable_ms_range=[min(r["rescue_to_stable_grasp_s"] for r in successes)*1000,max(r["rescue_to_stable_grasp_s"] for r in successes)*1000] if successes else None,
        prediction_ms_median=float(np.median(timings)) if timings else None,
        timing_scope="reaction/rescue in simulation time; compute/camera latency not injected")
    save(dest/"summary.json",summary);print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["generate","train","evaluate"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--model-dir",default="model")
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--init-checkpoint",type=Path)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--split",choices=["validation","test"],default="test")
    p.add_argument("--controller",choices=["learned","close_only","expert"],default="learned")
    p.add_argument("--image-mode",choices=["normal","black","repeat_latest"],default="normal")
    p.add_argument("--render",action="store_true")
    p.add_argument("--teacher-source",type=Path,help="reuse recorded physics attempts with identical configurations")
    p.add_argument("--seed-base",type=int,default=20261241)
    p.add_argument("--train-count",type=int,default=64)
    p.add_argument("--validation-count",type=int,default=24)
    p.add_argument("--test-count",type=int,default=24)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    {"generate":generate,"train":train,"evaluate":evaluate}[args.command](args)
