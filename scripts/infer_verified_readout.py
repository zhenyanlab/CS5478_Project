"""Run the trained imitation readout on a fresh natural-impact manifest and render outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contact_trigger_expert import fork, mp, prefix, save_npz, st, write
from diagnose_truth_pursuit import run_observed
from imitate_verified_catches import always_close, apply_weights, features, load_head, load_model
from render_binary_grasp import render_verified
from train_binary_grasp import score_episode, until_event
from train_contact_policy import rollout


def infer(job, *, original=False):
    weights, scenes, out, group = job
    core = load_model(weights.parent/"contact_policy68"/"candidate",256)
    first = load_head(weights.parent/"diverse72"/"six_xyz.pt")
    expanded = None if original else load_head(weights/"expanded.pt")
    ends, snaps, obs, *_ = prefix(scenes/"test"/str(group),history=True)
    tick = ends[0]
    assert not obs[tick-1,:2].any()
    decisions = 0

    def command(model, images, robot, plan):
        nonlocal decisions
        x = features(model, images, robot)
        base = apply_weights(x, plan[:,0,:3], first) if decisions<6 else plan[:,0,:3]
        decisions += 1
        return base if expanded is None else apply_weights(x,base,expanded)

    ok, actions, rows = rollout(core,tick,snaps,command,1000,action_transform=always_close,recovery=until_event)
    end, caught, truncated = score_episode(rows)
    assert ok==caught and not truncated and len(actions)==decisions and (actions[:,6]==1).all()
    recorded = rows[:end+1]
    replay_ok, _, replay = run_observed(fork(snaps[tick][0]), lambda s,j: actions[j])
    assert replay_ok==caught
    np.testing.assert_array_equal(replay, recorded)
    save_npz(out/f"{group}.npz", post=recorded, actions=actions)
    return dict(group=group, caught=bool(caught), event_ms=2*(end+1), decisions=decisions)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    scenes = a.out/"fresh"
    groups = [r["group"] for r in json.loads((scenes/"primary2000.json").read_text())]
    used = {r["group"] for r in json.loads((a.weights/"expanded_manifest.json").read_text())}
    used.update(r["group"] for r in json.loads((a.weights/"test_rows.json").read_text()))
    assert groups and len(set(groups))==len(groups) and used.isdisjoint(groups)
    with mp.Pool(4, st.init,(mp.Lock(),)) as pool:
        results = pool.map(infer,[(a.weights,scenes,a.out,g) for g in groups])
    weight_hash = hashlib.sha256((a.weights/"expanded.pt").read_bytes()).hexdigest()
    write(a.out/"results.json",dict(weights_sha256=weight_hash,total=len(groups),
                                      caught=sum(r["caught"] for r in results),rows=results))
    st.init(mp.Lock())
    for caught in (True,False):
        example = next((r for r in results if r["caught"]==caught),None)
        if example is not None:
            dest = a.out/("caught" if caught else "missed")
            dest.mkdir(exist_ok=True)
            g=example["group"]
            render_verified(scenes,dest,g,"immediate","expanded",a.out/f"{g}.npz",expected_caught=caught)
    print(results,flush=True)
