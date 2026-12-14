"""Fit a first-command correction on successful training strikes and replay held-out impacts."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from moving_dataset import mp, st
from relational61 import Sensor, camera, fileset, load_model, read, rollout, save, sequence
from report53 import verify
from training.screen_motion import projection_matrix, project_motion


def speed_bins(speed):
    return np.where(speed > 50, 1, np.where(speed < -50, -1, 0))


def fit_correction(features, residual, bins):
    # Cap the weight of sparse speed classes so a few examples cannot dominate.
    counts = Counter(bins.tolist())
    weights = np.array([min(8., len(bins) / (3 * counts[b])) for b in bins])
    weights /= weights.sum()
    mean = weights @ features
    scale = np.maximum(np.sqrt(weights @ (features - mean)**2), .05)
    x = (features - mean) / scale
    bias = weights @ residual
    gram = x.T @ (weights[:, None] * x)
    coef = np.linalg.solve(gram + .25 * np.eye(x.shape[1]), x.T @ (weights[:, None] * (residual - bias)))
    return dict(mean=mean, scale=scale, bias=bias, coef=coef)


@torch.inference_mode()
def observe(model, images, robot):
    plan, _, _, uv = model.with_motion(images, robot)
    last = robot[:, -1]
    visual = [(uv[:, -1] - 127.5) / 64]
    for lag in (1, 2, 4):
        visual.append((uv[:, -1] - uv[:, -1-lag]) / (4*lag))
    features = torch.cat([*visual, last[:, -6:], last[:, 34:48]], dim=1)
    return plan[:, 0].cpu().numpy(), features.cpu().numpy()


def correct(command, features, params):
    result = command.copy()
    delta = (features - params["mean"]) / params["scale"] @ params["coef"] + params["bias"]
    result[..., :3] = np.clip(result[..., :3] + np.clip(delta, -.5, .5), -1, 1)
    return result


def train(dataset, checkpoint, out):
    names = fileset(dataset)
    model = load_model(checkpoint, 256).cuda()
    matrix = projection_matrix(camera(st.make_cylinder_sim()[0], model.camera_preset))
    features, residual, speeds = [], [], []
    for start in range(0, len(names), 16):
        images, robot, expert, physical = [], [], [], []
        for name in names[start:start+16]:
            frames, ix, h, action, _, p, _ = sequence(dataset, name)
            images.append(frames[ix[0]])
            robot.append(h[0])
            expert.append(action[0, 0, :3])
            physical.append(p[0])
        p = torch.from_numpy(np.stack(physical))
        _, speed = project_motion(matrix, p[:, 6:9], p[:, 9:12])
        speeds.extend(speed[:, 0].tolist())
        cmd, x = observe(model, torch.tensor(np.stack(images), device="cuda"),
                         torch.tensor(np.stack(robot), device="cuda"))
        features.extend(x)
        residual.extend(np.stack(expert) - cmd[:, :3])
    bins = speed_bins(np.array(speeds))
    params = fit_correction(np.array(features), np.array(residual), bins)
    np.savez(out / "first_command.npz", **params)
    groups = {str(b): len({name.split("_")[1] for name, k in zip(names, bins) if k == b}) for b in (-1, 0, 1)}
    save(out / "training.json", dict(checkpoint=str(checkpoint), names=names, speed_threshold_px_s=50,
                                     counts={str(b): int((bins == b).sum()) for b in (-1, 0, 1)}, groups=groups))


@lru_cache(None)
def parameters(path):
    with np.load(path) as z:
        return dict(z)


def replay_case(job):
    test, checkpoint, out, count, row = job
    model = load_model(checkpoint, 256)
    folder = test / "test" / str(row["group"])
    case = read(folder / "cases.json")[row["id"]]
    assert case["spec"]["ball_mass_kg"] == .08 and row["grams"] == 80
    first = True

    @torch.inference_mode()
    def predict(inputs):
        nonlocal first
        rgb = torch.from_numpy(inputs["images"])[None]
        robot = torch.from_numpy(inputs["proprio"])[None]
        if first:
            command, x = observe(model, rgb, robot)
            a = correct(command, x, parameters(out / "first_command.npz"))[0]
            first = False
        else:
            a = model(rgb, robot)[0][0, 0].numpy().copy()
        a[3] = 1 if a[3] >= 0 else -1
        return a.clip(-1, 1)

    dest = out / f"eval{count}" / "actions_256" / f"fresh_{row['group']}_{row['id']}.npz"
    report, _ = rollout(st.base, folder, case, predict, opening=10, sensor_cls=Sensor,
                        record_path=dest, camera_preset=model.camera_preset)
    assert not first
    return dict(split="fresh", **row, **report)


def evaluate(test, checkpoint, out, count):
    rows = read(test / "primary2000.json")[:count]
    assert len(rows) == count
    dest = out / f"eval{count}"
    (dest / "actions_256").mkdir(exist_ok=True, parents=True)
    with mp.Pool(4, st.init, (mp.Lock(),)) as pool:
        results = pool.map(replay_case, [(test, checkpoint, out, count, r) for r in rows])
    verify(dest, "256", results)
    baseline = checkpoint / f"eval{count}"
    controls = [row for file in baseline.glob("w256_*.json") for row in read(file)]
    verify(baseline, "256", controls)
    original = {(r["group"], r["id"]): r for r in controls}
    assert set(original) == {(r["group"], r["id"]) for r in results}
    pairs = [(original[r["group"], r["id"]], r) for r in results]
    report = dict(n=count, baseline=sum(a["caught"] for a,b in pairs), corrected=sum(b["caught"] for a,b in pairs),
                  gained=sum(b["caught"] and not a["caught"] for a,b in pairs),
                  lost=sum(a["caught"] and not b["caught"] for a,b in pairs),
                  median_paired_change_early_gap_mm=float(np.median([b["distance_mm_early"]-a["distance_mm_early"] for a,b in pairs])),
                  records=results)
    save(dest / "comparison.json", report)
    print({k:v for k,v in report.items() if k != "records"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("dataset", "checkpoint", "out", "fixed", "natural"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train(args.dataset, args.checkpoint, args.out)
    evaluate(args.fixed, args.checkpoint, args.out, 64)
    evaluate(args.natural, args.checkpoint, args.out, 16)
