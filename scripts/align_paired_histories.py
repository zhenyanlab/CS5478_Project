"""Rebuild common decision histories of an existing batch with a full sensor warm-up."""
import argparse
import time
from pathlib import Path

import numpy as np

from collect_paired_decisions import common_history, fork, mp, package, prefix, read, save_npz, share_prefix, st
from post_loss import recovery_opening


def align(job):
    root, out, group = job
    row = read(out / "pairs" / f"{group}.json")
    if row["label"] == "ended_before_decision":
        return group
    demos = [out / "demonstrations" / f"{group}_{kind}.npz" for kind in ("hold", "retry") if row[kind + "_caught"]]
    with np.load(out / "checks" / f"{group}_keep.npz") as z:
        action = z["actions"][0]
    if demos:
        # The first nine observations (including warm-up) precede the branch action.
        with np.load(demos[0]) as z:
            common = z["frames"][:9], np.concatenate((z["robot"][0], z["robot"][1, -1:]))
        for path in demos:
            with np.load(path) as z:
                fields = dict(z)
            np.testing.assert_array_equal(fields["actions"][0], action)
            np.testing.assert_array_equal(fields["robot"][1], common[1][1:])
            share_prefix(fields["frames"], np.concatenate((fields["robot"][0], fields["robot"][1, -1:])), common)
            save_npz(path, **fields)
    else:
        ends, snaps, *_ = prefix(root / "train" / str(group), history=True)
        tick = ends[0]
        decision = fork(snaps[tick][0])
        with recovery_opening(10):
            st.step_legal(decision, action)
        common = common_history(snaps, tick, decision, action)
    save_npz(out / "pairs" / f"{group}.npz", images=common[0][1:], robot=common[1][1:], first_action=action)
    return group


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    scenes = read(out / "scenes.json")
    ids = scenes["groups"]
    marks = out / "aligned"
    marks.mkdir(exist_ok=True)
    seen = {int(p.stem) for p in marks.glob("*.ok")}
    with mp.Pool(4, st.init, (mp.Lock(),)) as pool:
        while len(seen) < len(ids):
            ready = [(Path(scenes["source"]), out, g) for g in ids if g not in seen and (out / "pairs" / f"{g}.json").exists()]
            if not ready:
                time.sleep(3)
                continue
            for group in pool.imap_unordered(align, ready):
                (marks / f"{group}.ok").touch()
                seen.add(group)
    package(out, [read(out / "pairs" / f"{g}.json") for g in ids])
