"""Generate strict demonstrations, train from scratch, and evaluate held-out scenes.

Example: python scripts/train_controlled_release.py generate --out results/base_v1
         python scripts/train_controlled_release.py train --out results/base_v1 --device cuda
         python scripts/train_controlled_release.py evaluate --out results/base_v1 --render
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from training.controlled_release import VERSION, WINDOW, curriculum, episode


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate(args):
    out = args.out
    if (out/"dataset.npz").exists() or (out/"manifest.json").exists():
        raise FileExistsError("Use a new output directory to preserve existing data and splits")
    manifest = dict(version=VERSION, train=curriculum(3101, args.train_count),
                    validation=curriculum(4101, args.val_count), test=curriculum(5101, args.test_count))
    write_json(out/"manifest.json", manifest)
    arrays, reports = {}, []
    for split in ("train", "validation"):
        xx, yy, groups = [], [], []
        for config in manifest[split]:
            report, x, y = episode(config)
            report["split"] = split
            reports.append(report)
            print(json.dumps(report), flush=True)
            write_json(out/"demonstration_reports.json", reports)
            if report["success"]:
                xx.append(x)
                yy.append(y)
                groups.extend([config["scene_id"]]*len(x))
        if not xx:
            raise RuntimeError(f"No strictly successful demonstrations for {split}")
        arrays[split+"_x"] = np.concatenate(xx)
        arrays[split+"_y"] = np.concatenate(yy)
        arrays[split+"_scene"] = np.asarray(groups)
    np.savez_compressed(out/"dataset.npz", **arrays)
    write_json(out/"dataset_summary.json", dict(version=VERSION, sha256=digest(out/"dataset.npz"),
        train_examples=len(arrays["train_x"]), validation_examples=len(arrays["validation_x"]),
        attempted=len(reports), accepted=sum(r["success"] for r in reports),
        scene_split="independent scene seeds; test scenes never used for training/checkpoint selection"))


def train(args):
    import torch
    from models.controlled_release_policy import ReleasePolicy, load_policy
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing silent CPU fallback")
    out = args.out
    dest = out/args.model_dir
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest/"best.pt"
    if checkpoint.exists():
        raise FileExistsError("Use --model-dir to preserve an earlier training run")
    data = np.load(out/args.dataset, allow_pickle=False)
    if set(data["train_scene"]) & set(data["validation_scene"]):
        raise ValueError("scene leakage between training and validation")
    x = torch.tensor(data["train_x"], device=args.device)
    y = torch.tensor(data["train_y"], device=args.device)
    vx = torch.tensor(data["validation_x"], device=args.device)
    vy = torch.tensor(data["validation_y"], device=args.device)
    model = ReleasePolicy().to(args.device)
    with torch.no_grad():
        model.mean.copy_(x.mean((0, 1)))
        model.scale.copy_(x.std((0, 1)).clamp(min=.05))
    initial = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.001)
    best, best_epoch, stale = float("inf"), 0, 0
    curve = []
    start = time.time()
    for epoch in range(args.epochs+1):
        if epoch:
            model.train()
            for indices in torch.randperm(len(x), device=args.device).split(128):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((model(x[indices])-y[indices])**2)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            tl = float(torch.mean((model(x)-y)**2).item())
            vl = float(torch.mean((model(vx)-vy)**2).item())
        curve.append(dict(epoch=epoch, train_mse=tl, validation_mse=vl))
        if vl < best:
            best, best_epoch, stale = vl, epoch, 0
            torch.save(dict(version=VERSION, window=WINDOW, model=model.state_dict(),
                epoch=epoch, validation_mse=vl, seed=args.seed,
                dataset_sha256=digest(out/args.dataset),
                scope="controlled release; learned translation; fixed closing/hold; ground-truth state"), checkpoint)
        else:
            stale += 1
        if epoch % 25 == 0:
            print(json.dumps(curve[-1]), flush=True)
            write_json(dest/"learning_curve.json", curve)
        if epoch >= 100 and stale >= 100:
            break
    loaded, predict, saved = load_policy(checkpoint, args.device)
    # Compare two separately loaded checkpoint instances, not live final weights.
    again, _, _ = load_policy(checkpoint, args.device)
    with torch.no_grad():
        reload_error = float((loaded(vx)-again(vx)).abs().max().item())
        best_train = float(torch.mean((loaded(x)-y)**2).item())
    delta = sum(float((v.detach().cpu()-initial[k]).abs().sum()) for k, v in loaded.named_parameters())
    report = dict(version=VERSION, initialized_from="random weights", device=args.device,
        gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else None,
        torch=str(torch.__version__), python=platform.python_version(),
        parameters=sum(p.numel() for p in loaded.parameters()),
        epochs_completed=curve[-1]["epoch"], selected_epoch=best_epoch,
        initial_train_mse=curve[0]["train_mse"], initial_validation_mse=curve[0]["validation_mse"],
        selected_train_mse=best_train, selected_validation_mse=best,
        weight_change_l1=delta, checkpoint_reload_max_error=reload_error,
        training_seconds=time.time()-start, checkpoint_sha256=digest(checkpoint),
        dataset_sha256=saved["dataset_sha256"], train_examples=len(x), validation_examples=len(vx))
    assert delta > 0 and reload_error == 0 and best < curve[0]["validation_mse"]
    write_json(dest/"learning_curve.json", curve)
    write_json(dest/"training_report.json", report)
    print(json.dumps(report), flush=True)


def evaluate(args):
    import torch
    from models.controlled_release_policy import load_policy
    torch.set_num_threads(1)
    checkpoint = args.out/args.model_dir/"best.pt"
    _, predict, _ = load_policy(checkpoint, "cpu")
    manifest = json.loads((args.out/"manifest.json").read_text(encoding="utf-8"))
    dest = args.out/args.model_dir/(args.split+"_evaluation")
    dest.mkdir(parents=True, exist_ok=True)
    reports = []
    for i, config in enumerate(manifest[args.split]):
        for mode in ("learned", "close_only"):
            result, _, _ = episode(config, mode, policy=predict,
                output=dest/f"{config['scene_id']}_{mode}", render=args.render and i == 0)
            reports.append(result)
            print(json.dumps(result), flush=True)
            write_json(dest/"episodes.json", reports)
    summary = dict(version=VERSION, split=args.split, checkpoint_sha256=digest(checkpoint),
                   total_scenes=len(manifest[args.split]))
    for mode in ("learned", "close_only"):
        selected = [r for r in reports if r["controller"] == mode]
        summary[mode] = dict(successes=sum(r["success"] for r in selected), trials=len(selected),
                             success_rate=sum(r["success"] for r in selected)/len(selected))
    write_json(dest/"summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "train", "evaluate"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--val-count", type=int, default=8)
    parser.add_argument("--test-count", type=int, default=12)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--dataset", default="dataset.npz")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"generate": generate, "train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
