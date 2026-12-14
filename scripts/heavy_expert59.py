"""Search exactly the frozen 80 g cases, keeping offline solutions separate from training."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from brake_intercept import solve
from moving_dataset import st


def frozen_heavy(dataset):
    rows = json.loads((dataset / "frozen.json").read_text())
    heavy = [(row["group"], row["id"]) for row in rows if row["grams"] == 80]
    if len(heavy) != 36 or len(set(heavy)) != len(heavy):
        raise ValueError(f"Unexpected frozen cases in {dataset}")
    return heavy


def search(root, output):
    budget = 240
    jobs = []
    for dataset in ("fresh56", "fresh58"):
        directory = output / dataset / "test_diagnostics"
        directory.mkdir(parents=True, exist_ok=True)
        for group, case in frozen_heavy(root / dataset):
            key = f"{group}_{case}"
            record = directory / (key + ".json")
            if record.exists():
                previous = json.loads(record.read_text())
                if previous["success"] and (directory / (key + ".npz")).exists():
                    continue
                if not previous["success"] and previous["attempt"] == budget:
                    continue
            jobs.append((root / dataset, directory, key, 10, budget, "test"))
    with mp.Pool(8, st.init, (mp.Lock(),)) as pool:
        for result in pool.imap_unordered(solve, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    search(args.results, args.output)
