"""Select distinct random training transports for another expert search after fast impacts."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_horizontal_direction import horizontal_speed
from impact_intercept import restore
from natural_impacts import FULL_ARM_CAMERA, mp, st, write
from physical61 import camera, quantities


def select(root, dataset, out, per_side):
    manifest = out / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    failures = []
    for path in sorted((root / "train").glob("*/natural_outcome.json")):
        row = json.loads(path.read_text())
        if row["status"] == "expert_failed" and row["grams"] == 80:
            if not (dataset / "data" / f"heavy61_{row['group']}_0_0.npz").exists():
                failures.append(row["group"])
    rng = np.random.default_rng(65031)
    sides = {-1: [], 1: []}
    scanned = 0
    for group in rng.permutation(failures).tolist():
        folder = root / "train" / str(group)
        case = json.loads((folder / "cases.json").read_text())[0]
        assert case["status"] == "eligible" and case["spec"]["ball_mass_kg"] == .08
        sim = restore(folder, case)
        scene = camera(sim, FULL_ARM_CAMERA)
        physical, _ = quantities(sim, scene, True)
        speed = horizontal_speed(scene, physical[6:9], physical[9:12])
        scanned += 1
        side = 1 if speed > 0 else -1
        if abs(speed) > 50 and len(sides[side]) < per_side:
            sides[side].append(dict(group=group, px_s=speed))
        if min(map(len, sides.values())) >= per_side:
            break
    selected = sides[-1] + sides[1]
    if min(map(len, sides.values())) < per_side:
        raise ValueError(f"Insufficient fast natural impacts among {scanned} training trials")
    result = dict(groups=[r["group"] for r in selected], seed=65032, budget=240,
                  scanned=scanned, per_side=per_side, threshold_px_s=50, records=selected)
    write(manifest, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("root", "dataset", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--per-side", type=int, default=16)
    args = ap.parse_args()
    st.init(mp.Lock())
    args.out.mkdir(parents=True, exist_ok=True)
    selected = select(args.root, args.dataset, args.out, args.per_side)
    print("Selected", len(selected["groups"]), "from", selected["scanned"], flush=True)
