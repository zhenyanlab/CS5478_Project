"""RGB8 scratch-training experiment: generate, train, evaluate, benchmark.

The network receives 8 raw RGB images + 8x34 robot/previous-action values.
Object ground truth is available to expert labels and acceptance, never policy inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np

from training.controlled_release import curriculum, episode
from training.visual_release import ImageHistory, VERSION, CAMERA, IMAGE_SIZE, WINDOW


def save(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(args):
    out = args.out
    if (out/"manifest.json").exists():
        raise FileExistsError("preserve previous run: choose a new output directory")
    manifest = dict(version=VERSION, camera=CAMERA, image_size=IMAGE_SIZE, input="8 RGB frames + 8x34 proprio; no object state",
                    train=curriculum(3101,32), validation=curriculum(4101,8), test=curriculum(5101,12))
    save(out/"manifest.json",manifest)
    reports,arrays = [],{}
    for split in ("train","validation"):
        images,proprio,labels,timestamps,scene = [],[],[],[],[]
        for cfg in manifest[split]:
            sensor = ImageHistory()
            report,x,y = episode(cfg,input_adapter=sensor)
            report.update(split=split,input_mode=VERSION)
            reports.append(report)
            save(out/"demonstration_reports.json",reports)
            print(json.dumps(dict(scene=cfg["scene_id"],success=report["success"],examples=len(y))),flush=True)
            if report["success"]:
                assert len(sensor.examples)==len(x)==len(y)
                images.extend(f["images"] for f in sensor.examples)
                timestamps.extend(f["times"] for f in sensor.examples)
                proprio.extend(x)
                labels.extend(y)
                scene.extend([cfg["scene_id"]]*len(y))
                if not (out/"eight_frames.png").exists():
                    from PIL import Image
                    Image.fromarray(np.concatenate(sensor.examples[0]["images"],axis=1)).save(out/"eight_frames.png")
        if not labels:
            raise RuntimeError(f"no accepted expert trajectories in {split}")
        arrays.update({split+"_images":np.stack(images),split+"_proprio":np.stack(proprio),
                       split+"_y":np.stack(labels),split+"_times":np.stack(timestamps),split+"_scene":np.array(scene)})
    np.savez_compressed(out/"dataset.npz",**arrays)
    save(out/"dataset_summary.json",dict(accepted=sum(r["success"] for r in reports),attempted=len(reports),
        train_examples=len(arrays["train_y"]),validation_examples=len(arrays["validation_y"]),
        images_shape=list(arrays["train_images"].shape),proprio_shape=list(arrays["train_proprio"].shape),
        dataset_sha256=sha(out/"dataset.npz"),padding="none; eight actual chronological captures"))


def train(args, *, model_class=None, loader=None, version=VERSION, camera=CAMERA):
    import torch
    from models.visual_release_policy import VisualReleasePolicy,load_visual_policy
    model_class = VisualReleasePolicy if model_class is None else model_class
    loader = load_visual_policy if loader is None else loader
    torch.set_num_threads(2)
    torch.manual_seed(20261209)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dest=args.out/args.model_dir
    dest.mkdir(exist_ok=True)
    path=dest/"best.pt"
    if path.exists():
        raise FileExistsError("use another --model-dir to preserve weights")
    data=np.load(args.out/"dataset.npz",allow_pickle=False)
    assert not set(data["train_scene"]) & set(data["validation_scene"])
    tensors={k:torch.as_tensor(data[k],device=args.device) for k in (
        "train_images","train_proprio","train_y","validation_images","validation_proprio","validation_y")}
    x,p,y=(tensors["train_"+k] for k in ("images","proprio","y"))
    vx,vp,vy=(tensors["validation_"+k] for k in ("images","proprio","y"))
    init_checkpoint=getattr(args,"init_checkpoint",None)
    model=model_class().to(args.device) if init_checkpoint is None else loader(init_checkpoint,args.device)[0]
    if hasattr(model,"mean"):
        with torch.no_grad():
            model.mean.copy_(p.mean((0,1)))
            model.scale.copy_(p.std((0,1)).clamp(min=.05))
    initial={k:v.detach().cpu().clone() for k,v in model.named_parameters()}
    learning_rate=getattr(args,"learning_rate",3e-4)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=.001)
    curve=[]
    best=float("inf")
    stale=0
    started=time.perf_counter()
    for epoch in range(args.epochs+1):
        if epoch:
            model.train()
            for idx in torch.randperm(len(y),device=args.device).split(32):
                optimizer.zero_grad(set_to_none=True)
                loss=((model(x[idx],p[idx])-y[idx])**2).mean()
                if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            def mse(a,b,c):
                return sum(float(((model(a[i:i+32],b[i:i+32])-c[i:i+32])**2).sum().item())
                           for i in range(0,len(c),32))/(len(c)*c.shape[-1])
            tl,vl=mse(x,p,y),mse(vx,vp,vy)
        curve.append(dict(epoch=epoch,train_mse=tl,validation_mse=vl))
        if vl<best:
            best=vl
            stale=0
            torch.save(dict(version=version,model=model.state_dict(),epoch=epoch,validation_mse=vl,
                            dataset_sha256=sha(args.out/"dataset.npz"),camera=camera,seed=20261209),path)
        else:stale+=1
        if epoch%10==0:
            print(json.dumps(curve[-1]),flush=True)
            save(dest/"learning_curve.json",curve)
        if epoch>=100 and stale>=75:break
    selected,predict,saved=loader(path,args.device)
    again,_,_=loader(path,args.device)
    with torch.inference_mode():
        reload_error=float((selected(vx[:8],vp[:8])-again(vx[:8],vp[:8])).abs().max().item())
        image_effect=float((selected(vx[:8],vp[:8])-selected(torch.zeros_like(vx[:8]),vp[:8])).abs().mean().item())
    delta=sum(float((v.detach().cpu()-initial[k]).abs().sum()) for k,v in selected.named_parameters())
    report=dict(version=version,device=args.device,gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else None,
        parameters=sum(p.numel() for p in model.parameters()),epochs_completed=curve[-1]["epoch"],selected_epoch=saved["epoch"],
        initialized_from="random weights" if init_checkpoint is None else str(init_checkpoint),
        initial_checkpoint_sha256=None if init_checkpoint is None else sha(init_checkpoint),learning_rate=learning_rate,
        initial_validation_mse=curve[0]["validation_mse"],selected_validation_mse=best,
        train_examples=len(y),validation_examples=len(vy),weight_change_l1=delta,checkpoint_reload_max_error=reload_error,
        validation_action_change_with_black_images=image_effect,training_seconds=time.perf_counter()-started,
        checkpoint_bytes=path.stat().st_size,checkpoint_sha256=sha(path),dataset_sha256=saved["dataset_sha256"])
    assert delta>0 and reload_error==0 and best<curve[0]["validation_mse"]
    save(dest/"training_report.json",report)
    save(dest/"learning_curve.json",curve)
    print(json.dumps(report),flush=True)


def evaluate(args):
    import torch
    from models.visual_release_policy import load_visual_policy
    torch.set_num_threads(1)
    path=args.out/args.model_dir/"best.pt"
    model,predict,_=load_visual_policy(path,args.device)
    configs=json.loads((args.out/"manifest.json").read_text())[args.split]
    dest=args.out/args.model_dir/f"{args.split}_{args.image_mode}"
    dest.mkdir(exist_ok=True)
    if (dest/"summary.json").exists():raise FileExistsError("evaluation already recorded")
    reports=[]
    predict_ms=[]
    def timed_predict(features):
        started=time.perf_counter()
        result=predict(features)
        predict_ms.append((time.perf_counter()-started)*1000)
        return result
    for i,cfg in enumerate(configs):
        sensor=ImageHistory(args.image_mode)
        report,_,_=episode(cfg,"learned",policy=timed_predict,input_adapter=sensor,
                           output=dest/cfg["scene_id"],render=args.render and i==0)
        report.update(input_mode=VERSION,image_mode=args.image_mode,
            first_frame_times=sensor.examples[0]["times"].tolist() if sensor.examples else [],
            capture_ms_mean=float(np.mean(sensor.capture_ms)) if sensor.capture_ms else None)
        save(dest/cfg["scene_id"]/"report.json",report)
        reports.append(report)
        save(dest/"episodes.json",reports)
        print(json.dumps(dict(scene=cfg["scene_id"],success=report["success"],hold=report["continuous_bilateral_s"])),flush=True)
    summary=dict(split=args.split,image_mode=args.image_mode,successes=sum(r["success"] for r in reports),trials=len(reports),
        checkpoint_sha256=sha(path),inference_device=args.device,predict_ms_p50=float(np.median(predict_ms)),
        predict_ms_p95=float(np.percentile(predict_ms,95)),
        mean_capture_ms=float(np.mean([r["capture_ms_mean"] for r in reports])),
        timing_scope="measured wall time; physics does not model camera/inference latency")
    save(dest/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["generate","train","evaluate"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--epochs",type=int,default=250)
    parser.add_argument("--model-dir",default="model")
    parser.add_argument("--split",choices=["validation","test"],default="test")
    parser.add_argument("--image-mode",choices=["normal","black","repeat_latest"],default="normal")
    parser.add_argument("--render",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    {"generate":generate,"train":train,"evaluate":evaluate}[args.command](args)
