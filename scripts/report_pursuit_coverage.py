"""Measure how far the gripper deviated from the recorded expert at takeover."""
import argparse
import json
from pathlib import Path

import numpy as np

from natural_impacts import write
from relational61 import load_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("run", "dataset", "base"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = load_model(args.base, 256)
    indices = slice(48, 51)  # FK position in world coordinates, metres.
    scale = model.robot_scale.reshape(-1)[indices].numpy()
    mean = model.robot_mean.reshape(-1)[indices].numpy()
    output = {}
    for label, filename in (("previous_six", "corrections.json"), ("early", "base_corrections.json")):
        data = json.loads((args.run/filename).read_text())
        cases = []
        for r in data:
            if not r["branches"]:
                continue
            with np.load(args.dataset/"labels"/f"heavy67_{r['group']}_0_0.npz") as z:
                expert = z["physical"][7:, :3]
            for b in r["branches"]:
                with np.load(args.run/"branches"/b["file"]) as z:
                    # The frozen encoder concatenates its 256 embedding and 54 normalized sensors.
                    recorded = z["encoded"][0, 256:310][indices]
                    uncensored = bool((np.abs(recorded) < 10).all())
                    distance = float(np.linalg.norm(recorded * scale + mean - expert[b["depth"]])) * 1000
                    assert z["actions"].shape[1] == 7 and z["target"].shape == (b["samples"], 3)
                    np.testing.assert_array_equal(z["target"], z["actions"][b["depth"]:b["depth"]+b["samples"], :3].astype(np.float32))
                cases.append(dict(group=r["group"], depth=b["depth"], samples=b["samples"],
                                  offset_mm=distance if uncensored else None))
        by_time = {}
        for depth in (1, 3, 5):
            values = [x["offset_mm"] for x in cases if x["depth"] == depth and x["offset_mm"] is not None]
            if values:
                by_time[str(20*depth)] = dict(n=len(values),median_mm=float(np.median(values)),max_mm=max(values))
        output[label] = dict(groups=len({x["group"] for x in cases}), branches=len(cases),
                             windows=sum(x["samples"] for x in cases), by_ms=by_time, cases=cases)
    write(args.run/"coverage.json", output)
