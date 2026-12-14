"""Generate a disjoint test batch of natural losses from moving, closed-grip transports."""
import argparse
from pathlib import Path

from natural_impacts import collect, write
from paired_random_releases import read


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=861217)
    parser.add_argument("--start-index", type=int, default=905000)
    args = parser.parse_args()
    root = args.out / "fresh"
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(seed=args.seed, goal=64, ball_mass_kg=.08)
    if not (root / "plan.json").exists():
        write(root / "plan.json", plan)
    assert read(root / "plan.json") == plan
    if not (root / "natural_test_progress.json").exists():
        write(root / "natural_test_progress.json", dict(next_index=args.start_index, outcomes={}, selected=[]))
    collect(root, args.out, "test", 64, 8)
