"""Replay the improved-at-80-ms misses against their matched successful expert."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_contact_paths import at, trial
from contact_trigger_expert import consecutive_free, mp, prefix, recovery_opening, st, write
from feedback_intercept import attempt
from jaw_replay import replay


def event_ms(post, column):
    indexes = np.flatnonzero(post[:, column])
    return int(2 * (indexes[0] + 1)) if len(indexes) else None


def describe(initial, sequence, prior, passive):
    policy = lambda sim, j: at(sequence, j)
    result, actions, post, path = trial(initial, policy, prior, passive, record=True)
    geometry, commands, contacts = replay(initial, policy)
    np.testing.assert_array_equal(commands, actions)
    np.testing.assert_array_equal(contacts, post)
    closing = geometry["first_closing"]
    events = dict(**result, close_ms=geometry["close_command_ms"],
                  jaw_narrowing_ms=closing["ms"] if closing else None,
                  robot_contact_ms=event_ms(post, 0), bilateral_ms=event_ms(post, 3),
                  ground_ms=event_ms(post, 1))
    return events, actions, post, path


def hybrid_action(j, expert, network, part, duration):
    action = at(network, j).copy()
    if duration is None or j < duration:
        action[part] = at(expert, j)[part]
    return action


def analyze(job):
    scenes, experts, run, group, mode, gap80, reference = job
    ends, snapshots, before, *_ = prefix(scenes / "test" / str(group))
    e = json.loads((experts / "test" / f"{group}.json").read_text())["results"][mode]
    tick = ends[mode == "delayed"]
    assert e["caught"] and e["passive_fell"] and tick == e["tick"]
    initial = snapshots[tick][0]
    prior = consecutive_free(before[:tick][::-1])
    with recovery_opening(10):
        _, _, expert_sequence = attempt(initial, e["params"])
    expert, ea, _, ep = describe(initial, expert_sequence, prior, e["passive_fell"])
    assert expert["caught"] and expert["free_ms"] == 2 * e["free_steps"]
    for row, saved in zip(ep, reference, strict=True):
        for field in ("ms", "gap_mm", "jaw_mm", "command_grip", "cmd_mps_x", "cmd_mps_y", "cmd_mps_z"):
            np.testing.assert_allclose(row[field], float(saved[field]), rtol=0, atol=1e-8)
    with np.load(run / "traces" / f"{group}_{mode}.npz") as z:
        network, na, post, npth = describe(initial, z["actions"], prior, e["passive_fell"])
        np.testing.assert_array_equal(na, z["actions"])
        np.testing.assert_array_equal(post, z["post"])
    assert not network["caught"]
    np.testing.assert_allclose(npth[4]["gap_mm"], gap80, atol=1e-7)
    for prefix_name in ("hand_", "cyl_"):
        for axis in "xyz":
            assert ep[0][prefix_name+axis] == npth[0][prefix_name+axis]
    hybrids = {}
    for name, part, duration in (("expert_xyz_80ms", slice(0, 3), 4),
                                  ("expert_xyz_all", slice(0, 3), None),
                                  ("expert_grip_all", 6, None)):
        policy = lambda s, j: hybrid_action(j, ea, na, part, duration)
        hybrids[name] = trial(initial, policy, prior, e["passive_fell"])[0]
    errors = []
    for a, b in zip(ep, npth):
        delta = [1000 * (b["hand_"+k] - a["hand_"+k]) for k in "xyz"]
        errors.append(dict(ms=a["ms"], hand_separation_mm=float(np.linalg.norm(delta)),
                           hand_z_difference_mm=delta[2], expert_gap_mm=a["gap_mm"],
                           network_gap_mm=b["gap_mm"]))
    return (dict(group=group, mode=mode, expert=expert, network=network,
                 hybrids=hybrids, aligned=errors),
            [dict(group=group, mode=mode, policy=label, **r)
             for label, series in (("expert", ep), ("network", npth)) for r in series])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scenes", "experts", "first_xyz", "expert_paths", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.expert_paths.open() as f:
        references = {}
        for row in csv.DictReader(f):
            if row["policy"] == "expert":
                references.setdefault((int(row["group"]), row["mode"]), []).append(row)
    jobs = []
    for r in json.loads((args.first_xyz / "evaluation.json").read_text())["records"]:
        for mode, policies in r["results"].items():
            old, new = policies["baseline"], policies["first_xyz"]
            key = (r["group"], mode)
            if key in references and not new["caught"] and new["gap80_mm"] < old["gap80_mm"]:
                jobs.append((args.scenes, args.experts, args.first_xyz, *key, new["gap80_mm"], references[key]))
    assert len(jobs) == 8
    with mp.Pool(4, st.init, (mp.Lock(),)) as pool:
        results = pool.map(analyze, jobs)
    args.out.mkdir(exist_ok=True, parents=True)
    rows = [r for _, paths in results for r in paths]
    with (args.out / "aligned_paths.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write(args.out / "cases.json", [case for case, _ in results])
