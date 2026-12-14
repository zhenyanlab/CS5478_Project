"""Export impact provenance on the simulator and audit the downloaded training archive."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_corrective_grasps import audit, verify_demos
from contact_trigger_expert import write
from paired_random_releases import read


def provenance(out):
    plan = read(out/"scenes.json")
    root = Path(plan["source"])/"train"
    cases = []
    for g in plan["groups"]:
        source = root/str(g)
        motion = read(source/"motion.json")
        collision = read(source/"cases.json")[0]
        original = read(source/"natural_outcome.json")
        assert motion["valid"] and motion["stable"] and motion["control"]
        assert original["grams"] == 80 and original["group"] == g
        assert collision["status"] == "eligible" and collision["spec"]["ball_mass_kg"] == .08
        cases.append(dict(group=g,span=motion["span"],strike=collision["spec"],original=original["status"]))
    write(out/"impacts.json",cases)


def check_groups(spec,rows,prior):
    groups = spec["groups"]
    assert len(set(groups)) == len(groups) and groups
    assert set(groups).isdisjoint(prior) and set(groups).isdisjoint(spec["excluded"])
    assert [r["group"] for r in rows] == groups
    assert all(not r["previous"] and 1 <= r["trials"] <= 16 for r in rows)
    assert spec["ball_grams"] == 80 and spec["decision_ms"] == 0


def audit_archive(out,prior):
    path = out/"corrections.zip"
    with ZipFile(path) as z:
        assert z.testzip() is None
        spec = json.loads(z.read("scenes.json"))
        manifest = json.loads(z.read("manifest.json"))
        assert manifest == read(out/"manifest.json")
        rows = manifest["rows"]
        check_groups(spec,rows,prior)
        wins = [r for r in rows if r["success"]]
        assert wins
        expected = ["scenes.json","manifest.json"]
        for r in wins:
            expected.extend([f"demos/{r['group']}.npz", f"aperture/{r['group']}.npy"])
        assert sorted(z.namelist()) == sorted(expected)
        verify_demos(z,wins,decision_step=0)
    cases = read(out/"impacts.json")
    assert [c["group"] for c in cases] == spec["groups"]
    assert all(c["strike"]["ball_mass_kg"] == .08 for c in cases)
    assert len(set(tuple(c["span"]) for c in cases)) == len(cases)
    assert len(set(json.dumps(c["strike"],sort_keys=True) for c in cases)) == len(cases)
    case = {c["group"]: c for c in cases}
    speeds = [case[r["group"]]["strike"]["speed"] for r in wins]
    doubles = [r for r in wins if len(r["close_ms"]) == 2]
    summary = dict(scenes=len(rows),trials=sum(r["trials"] for r in rows),
                   demos=len(wins),double=len(doubles))
    assert summary == manifest["summary"]
    return dict(**summary,seed=spec["seed"],single=len(wins)-len(doubles),
                unsuccessful_scenes=len(rows)-len(wins),
                original_failure_scenes=sum(c["original"]=="expert_failed" for c in cases),
                successful_on_original_failures=sum(case[r["group"]]["original"]=="expert_failed" for r in wins),
                action_windows=sum((r["catch_ms"]+19)//20 for r in wins),
                strike_speed_m_s=[min(speeds),max(speeds)],
                catch_ms_median=float(np.median([r["catch_ms"] for r in wins])),
                size=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def report(out):
    prior = set()
    old = audit(out.parent,prior_groups=prior)
    current = audit_archive(out,prior)
    n = current["demos"]
    current.update(total_records=old["total_records"]+n, total_scenes=old["total_scenes"]+n,
                   retry_records=old["old_retry_records"]+old["new_records"]+n,
                   retry_scenes=old["retry_scenes"]+n,double_reclosures=old["double_reclosures"]+current["double"])
    write(out/"audit.json",current)
    print(current)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--provenance",action="store_true")
    args=parser.parse_args()
    (provenance if args.provenance else report)(args.out)
