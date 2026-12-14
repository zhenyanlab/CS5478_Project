"""Collect independently replayed positive demonstrations on new training transports."""
import argparse
import json
from pathlib import Path

import numpy as np

from contact_trigger_expert import fork, mp, prefix, save_npz, st, write
from diagnose_truth_pursuit import plan_first, run_observed, track
from wide_impacts import run

SEED = 790817


def attempt(job):
    out, group = job
    root = out/"new_scenes"
    folder = root/"train"/str(group)
    marker = folder/"expert_result.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    run((root, group, 1, SEED, True, "heavy", "train", "natural"))
    names = []
    if (folder/"0.npz").is_file():
        ends, snaps, *_ = prefix(folder)
        sim = snaps[ends[0]][0]
        for name in ("track", "predict"):
            def policy(s, j):
                return plan_first(s) if name == "predict" and j == 0 else track(s)
            caught, actions, post = run_observed(fork(sim), policy)
            if caught:
                ok, _, checked = run_observed(fork(sim), lambda s, j: actions[j])
                assert ok
                np.testing.assert_array_equal(post, checked)
                save_npz(folder/(name+".npz"), actions=actions, post=post)
                names.append(name)
    row = dict(group=group, root=str(root), names=names)
    write(marker, row)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--goal", type=int, default=32)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    root = a.out/"new_scenes"
    root.mkdir(exist_ok=True)
    plan = root/"plan.json"
    if not plan.exists():
        write(plan, dict(seed=SEED, ball_mass_kg=.08))
    assert json.loads(plan.read_text()) == dict(seed=SEED, ball_mass_kg=.08)
    rows = []
    with mp.Pool(5, st.init, (mp.Lock(),)) as pool:
        while sum(bool(r["names"]) for r in rows) < a.goal:
            start = len(rows)
            rows.extend(pool.map(attempt, [(a.out, 4800001 + 4*i) for i in range(start, start+5)]))
            write(a.out/"collection_progress.json", rows)
    write(a.out/"new_manifest.json", [r for r in rows if r["names"]])
