"""Measure whether the frozen visual tracker can recover direction on fast strikes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from relational61 import load_model, save


def summarize(predicted, truth):
    return dict(mae_px_s=float(np.mean(np.abs(predicted - truth))),
                left_correct=int(np.sum((predicted < 0) & (truth < 0))),
                right_correct=int(np.sum((predicted > 0) & (truth > 0))))


@torch.inference_mode()
def run(checkpoint, experiment):
    model = load_model(checkpoint, 256)
    samples = json.loads((experiment / "fast_retries/manifest.json").read_text())["records"]
    x, y = [], []
    for row in samples:
        with np.load(experiment / "fast_clips" / f"{row['group']}.npz") as clip:
            frames = clip["frames"]
            assert frames.shape == (8,256,256,3) and frames.dtype == np.uint8
            assert clip["uv"].shape == (8,2) and np.isfinite(clip["uv"]).all()
        _, uv = model.locate(torch.from_numpy(frames)[None])
        x.append([float((uv[0,-1,0]-uv[0,-1-lag,0])/(.02*lag)) for lag in (1,2)])
        y.append(row["px_s"])
    x, y = np.array(x), np.array(y)
    mean, scale = x.mean(0), x.std(0).clip(1)
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + len(z) * .25 * np.eye(2), z.T @ (y-y.mean()))
    cases = json.loads((checkpoint / "direction.json").read_text())["records"]
    assert {r["group"] for r in samples}.isdisjoint(r["group"] for r in cases)
    test = np.array([[r["outputs"][key]["predicted_px_s"] for key in ("visual_20ms","visual_40ms")] for r in cases])
    truth = np.array([r["actual_px_s"] for r in cases])
    assert np.isfinite(test).all() and np.isfinite(x).all()
    fitted = ((test - mean) / scale) @ coef + y.mean()
    result = dict(training=len(y), test_left=int((truth<0).sum()), test_right=int((truth>0).sum()),
                  geometry=summarize(np.array([r["outputs"]["normal"]["predicted_px_s"] for r in cases]),truth),
                  visual_40ms=summarize(test[:,1],truth), fitted=summarize(fitted,truth),
                  mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(), intercept=float(y.mean()))
    save(experiment / "velocity_probe.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.experiment)
