"""Audit the delivered training archive, including common inputs and actual terminal events."""
import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def audit(path):
    counts = Counter()
    positive_groups = set()
    windows = 0
    relatives = set()
    with ZipFile(path) as z:
        assert z.testzip() is None
        rows = json.loads(z.read("manifest.json"))["rows"]
        scenes = json.loads(z.read("scenes.json"))
        ids = scenes["groups"]
        assert len(set(ids)) == len(rows) == len(ids)
        assert set(ids) == {r["group"] for r in rows} and scenes["ball_grams"] == 80
        for r in rows:
            g = r["group"]
            counts[r["label"]] += 1
            if r["label"] == "ended_before_decision":
                assert r["ms"] <= scenes["decision_ms"]
                continue
            pair_name = f"pairs/{g}.npz"
            relatives.add(pair_name)
            with np.load(io.BytesIO(z.read(pair_name))) as pair:
                rgb, robot, first = pair["images"], pair["robot"], pair["first_action"]
            assert rgb.shape == (8, 256, 256, 3) and rgb.dtype == np.uint8
            assert all(frame.std() > 1 for frame in rgb)
            assert robot.shape == (8, 54) and np.isfinite(robot).all()
            assert r["label"] == {(True, True): "both", (True, False): "hold_only",
                                  (False, True): "retry_only", (False, False): "neither"}[r["hold_caught"], r["retry_caught"]]
            for kind in ("hold", "retry"):
                if not r[kind + "_caught"]:
                    continue
                name = f"demonstrations/{g}_{kind}.npz"
                relatives.add(name)
                positive_groups.add(g)
                with np.load(io.BytesIO(z.read(name))) as demo:
                    act, post = demo["actions"], demo["post"]
                    assert int(demo["grams"]) == 80 and act.shape[1] == 7
                    assert not post[:, 1].any() and not post[:-1, 3].any() and post[-1, 3] > 0
                    assert np.array_equal(demo["frames"][demo["indices"][1]], rgb)
                    assert np.array_equal(demo["robot"][1], robot) and np.array_equal(act[0], first)
                    np.testing.assert_array_equal(demo["indices"], np.arange(len(act))[:, None] + np.arange(8))
                    if kind == "retry":
                        assert act[1, 6] < 0 and act[-1, 6] > 0 and r["reopened_mm"] >= 1
                    else:
                        assert (act[:, 6] == 1).all()
                    windows += len(act)
        assert set(z.namelist()) == relatives | {"scenes.json", "manifest.json"}
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(scenes=len(rows), pairs=len(rows) - counts["ended_before_decision"], outcomes=dict(counts),
                positive_scenes=sorted(positive_groups), hold_demos=counts["both"] + counts["hold_only"],
                retry_demos=counts["both"] + counts["retry_only"], action_windows=windows, sha256=digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    result = audit(a.archive)
    a.report.write_text(json.dumps(result, indent=2))
    print(dict(result, positive_scenes=len(result["positive_scenes"])))
