"""Replay the two controllers on identical held-out 80 g impacts."""
import argparse
from pathlib import Path

from contact_trigger_expert import mp, st, write
from distill_second_intercepts import simulate
from evaluate_timed_intercept import run_case
from paired_random_releases import read


def compare(job):
    runs, out, root, group, tag = job
    old = simulate((runs / "retry_expert83", root / "test" / str(group), group, tag, None),
                   checks_dir=out / "baseline_checks")
    new = run_case((out, root, group, ["continuous_settled"]))["results"]["continuous_settled"]
    return dict(group=group, previous=old, continuous=new)


def evaluate(runs, split):
    root = runs / ("timed_intercept82" if split == "repeat48" else "paired200_80") / "fresh"
    out = runs / ("continuous_grasp85_" + split)
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "baseline_checks").mkdir(exist_ok=True)
    groups = [r["group"] for r in read(root / "primary2000.json")]
    used = {r["group"] for r in read(runs / "visual_intercept81" / "training_manifest.json")}
    used.update(read(runs / "paired_decisions84" / "scenes.json")["groups"])
    used.update(r["group"] for r in read(runs / "retry_expert83" / "fit.json")["episodes"])
    if split == "separate200":
        used.update(r["group"] for r in read(runs / "timed_intercept82" / "fresh" / "primary2000.json"))
    assert len(groups) == len(set(groups)) == (48 if split == "repeat48" else 200) and used.isdisjoint(groups)
    tag = read(runs / "retry_expert83" / "locked.json")["tag"]
    jobs = [(runs, out, root, g, tag) for g in groups]
    with mp.Pool(8, st.init, (mp.Lock(),)) as pool:
        rows = pool.map(compare, jobs)
    old = [r["previous"] for r in rows]
    new = [r["continuous"] for r in rows]
    report = dict(scenes=len(rows), previous_catches=sum(r["caught"] for r in old),
                  continuous_catches=sum(r["caught"] for r in new),
                  previous_reopened_catches=sum(r["retry"] for r in old),
                  continuous_reopened_catches=sum(r["verified_retry"] for r in new),
                  scenes_with_reclosure=sum(r["physical_reclosures"] > 0 for r in new),
                  scenes_with_several_reclosures=sum(r["physical_reclosures"] >= 2 for r in new),
                  gained=sum(b["caught"] and not a["caught"] for a,b in zip(old,new)),
                  lost=sum(a["caught"] and not b["caught"] for a,b in zip(old,new)))
    write(out / "rows.json", rows)
    write(out / "summary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("split", choices=["repeat48", "separate200"])
    args = parser.parse_args()
    evaluate(args.runs, args.split)
