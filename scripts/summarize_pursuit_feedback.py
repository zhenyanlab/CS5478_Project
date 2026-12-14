"""Summarize paired distances and check saved collision traces for both policies."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def verify_trace(path, caught, passive):
    with np.load(path) as trace:
        post = trace["post"]
        before = int(trace["prior_free"])
        contact = np.flatnonzero(post[:, :2].any(axis=1))
        free = int(contact[0]) if contact.size else len(post)
        held = len(post) >= 6000 and post[-6000:, 3].all()
        assert bool(held and not post[:, 1].any() and before + free >= 10 and passive) == caught


def summarize(pairs):
    result = {"n": len(pairs), "caught": {k: sum(p[k]["caught"] for p in pairs) for k in ("first", "six")}}
    result["gained"] = sum(p["six"]["caught"] and not p["first"]["caught"] for p in pairs)
    result["lost"] = sum(p["first"]["caught"] and not p["six"]["caught"] for p in pairs)
    result["distance_mm"] = {}
    for ms in ("40", "80", "120"):
        gaps = [[p[k].get("distance_mm", {}).get(ms) for k in ("first", "six")] for p in pairs]
        valid = [(a, b) for a, b in gaps if a is not None and b is not None]
        if valid:
            result["distance_mm"][ms] = dict(n=len(valid), first=median(a for a,b in valid),
                six=median(b for a,b in valid), paired_change=median(b-a for a,b in valid),
                nearer=sum(b<a for a,b in valid))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    out = {}
    failures = {(r["group"], r["mode"]) for r in json.loads((args.previous/"misses/cases.json").read_text())}
    selected = []
    traces = 0
    for split in ("benchmark", "fresh"):
        data = json.loads((args.run/(split+".json")).read_text())
        for row in data:
            for mode, policies in row["results"].items():
                if (row["group"], mode) in failures:
                    selected.append(policies)
                for k, record in policies.items():
                    if record["triggered"]:
                        tag = f"{row['group']}_{mode}"
                        path = args.run/"traces"/f"{tag}_{k}.npz"
                        if split == "benchmark" and k == "first":
                            path = args.previous/"traces"/f"{tag}.npz"
                        verify_trace(path, record["caught"], row["passive_fell"])
                        traces += 1
        out[split] = {mode:summarize([r["results"][mode] for r in data]) for mode in ("immediate", "delayed")}
    assert len(selected) == len(failures) == 8
    out["eight_misses"] = summarize(selected)
    out["traces_verified"] = traces
    (args.run/"summary.json").write_text(json.dumps(out, indent=2))
