"""Fit the correction-augmented policy once, then compare it to its predecessor."""
import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from contact_trigger_expert import mp, st, write
from summarize_pursuit_feedback import summarize, verify_trace
from train_pursuit_feedback import evaluate_scene, train


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("training_scenes", "dataset", "base", "benchmark", "previous", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    st.init(mp.Lock())
    train(a.training_scenes, a.dataset, a.base, a.out, corrections=a.out)
    digest = hashlib.sha256((a.out/"six_xyz.pt").read_bytes()).hexdigest()
    used = set(json.loads((a.out/"training.json").read_text())["groups"])
    (a.out/"traces").mkdir(exist_ok=True)
    summary = dict(weights_sha256=digest, models={"first":"previous_six_step","six":"correction_augmented"})
    for split, scenes, expected in (("benchmark", a.benchmark, 64), ("prior24", a.previous/"fresh", 24),
                                     ("new48", a.out/"fresh", 48)):
        groups = [r["group"] for r in json.loads((scenes/"primary2000.json").read_text())]
        assert len(groups) == len(set(groups)) == expected and used.isdisjoint(groups)
        used.update(groups)
        archive = {}
        if split != "new48":
            archive_file = "benchmark.json" if split == "benchmark" else "fresh.json"
            archive = {r["group"]: r for r in json.loads((a.previous/archive_file).read_text())}
            assert set(archive) == set(groups)
        jobs = [(scenes,a.base,a.previous,a.out,g,archive.get(g)) for g in groups]
        with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
            rows = pool.map(partial(evaluate_scene, compare_six=True), jobs)
        traces = 0
        for r in rows:
            for mode, pair in r["results"].items():
                for key, record in pair.items():
                    if record["triggered"]:
                        archived = bool(archive) and key == "first"
                        folder, suffix = (a.previous, "six") if archived else (a.out, key)
                        file = folder/"traces"/f"{r['group']}_{mode}_{suffix}.npz"
                        verify_trace(file, record["caught"], r["passive_fell"])
                        traces += 1
        write(a.out/(split+".json"),rows)
        summary[split] = {mode:summarize([r["results"][mode] for r in rows]) for mode in ("immediate","delayed")}
        summary[split]["verified_traces"] = traces
        assert digest == hashlib.sha256((a.out/"six_xyz.pt").read_bytes()).hexdigest()
        write(a.out/"comparison.json",summary)
        print(split, [summary[split][m]["caught"] for m in ("immediate","delayed")],flush=True)
