"""Diagnose airborne misses using exact MuJoCo state and legal, closed-grip actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from contact_trigger_expert import fork, mp, prefix, save_npz, st, write
from feedback_intercept import feedback
from impact_retry import hold_action
from train_binary_grasp import first_event

# Fixed before examining either split. Predict relative displacement over 40 ms.
PARAMS = (.04, 28., 1., 0., 0., .04, .025, 1., .5)


def track(sim):
    command, _ = feedback(sim, PARAMS, True, False)
    return command


def contact_row(sim):
    c = st.contacts(sim)
    return [c["robot_contacts"], c["ground_contacts"], c["ball_contacts"],
            st.pad_bilateral(sim)["bilateral"]]


def rank_branch(rows, distance):
    event = first_event(rows)
    if event is None:
        return 1, -distance
    index, caught = event
    return (2, -index) if caught else (0, index)


def plan_first(sim):
    initial = track(sim)
    candidates = [initial, hold_action(1)]
    for axis in range(3):
        for sign in (-1, 1):
            command = initial.copy()
            command[axis] = sign
            candidates.append(command)
    scores = []
    for first in candidates:
        branch = fork(sim)
        rows = []
        for j in range(3):
            st.step_legal(branch, first if j == 0 else track(branch),
                          after_substep=lambda s: rows.append(contact_row(s)))
            if first_event(rows) is not None:
                break
        hand = branch.ids.hand_body
        pinch = branch.data.xpos[hand] + .103 * branch.data.xmat[hand].reshape(3, 3)[:, 2]
        distance = np.linalg.norm(pinch - branch.data.xpos[branch.ids.object_body])
        scores.append(rank_branch(rows, distance))
    return candidates[max(range(len(scores)), key=scores.__getitem__)]


def run_observed(sim, policy):
    # Observe only this trajectory. The planner advances separate MuJoCo copies.
    rows, actions = [], []
    for j in range(1000):
        command = policy(sim, j)
        actions.append(command.copy())
        recent = []
        st.step_legal(sim, command, after_substep=lambda s: recent.append(contact_row(s)))
        event = first_event(recent)
        if event is not None:
            i, caught = event
            rows.extend(recent[:i+1])
            return caught, np.asarray(actions), np.asarray(rows)
        rows.extend(recent)
    raise RuntimeError("No grasp or landing within the simulation limit")


def run_case(job):
    folder, group, split, old, out = job
    ends, snaps, obs, *_ = prefix(folder)
    release = ends[0]
    assert not obs[release - 1, :2].any()
    sim = snaps[release][0]
    result = {"group": group, "split": split, "previous": old}
    for name in ("zero", "track", "predict"):
        def policy(s, j):
            if name == "zero":
                return hold_action(1)
            if name == "predict" and j == 0:
                return plan_first(s)
            return track(s)
        caught, actions, post = run_observed(fork(sim), policy)
        assert (actions[:, 6] == 1).all() and np.isfinite(actions).all()
        replay_caught, _, replay = run_observed(fork(sim), lambda s, j: actions[j])
        assert caught == replay_caught
        np.testing.assert_array_equal(post, replay)
        save_npz(out / f"{split}_{group}_{name}.npz", post=post, actions=actions, release=release)
        result[name] = dict(caught=caught, event_ms=2*len(post))
    return result


def jobs(run, out):
    hard = []
    for r in json.loads((run / "train_manifest.json").read_text()):
        g = r["group"]
        with np.load(run / "branches" / f"{g}.npz") as z:
            if not z["rewards"].any():
                hard.append((Path(r["root"])/"train"/str(g), g, "misses", False, out))
    test = []
    for r in json.loads((run / "independent.json").read_text()):
        g = r["group"]
        test.append((run/"fresh"/"test"/str(g), g, "test", bool(r["results"]["previous"]["caught"]), out))
    assert len(hard) == 101 and len(test) == 80
    assert len({r[1] for r in hard + test}) == 181
    return hard + test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    cases = jobs(a.previous, a.out)
    with mp.Pool(7, st.init, (mp.Lock(),)) as pool:
        rows = list(pool.imap_unordered(run_case, cases))
    rows.sort(key=lambda r:(r["split"], r["group"]))
    write(a.out/"rows.json", rows)
    counts = {}
    for split in ("misses", "test"):
        fold = [r for r in rows if r["split"] == split]
        counts[split] = {}
        for method in ("zero", "track", "predict"):
            counts[split][method] = dict(total=len(fold), caught=sum(r[method]["caught"] for r in fold),
                gained=sum(r[method]["caught"] and not r["previous"] for r in fold),
                lost=sum(r["previous"] and not r[method]["caught"] for r in fold))
    write(a.out/"summary.json", counts)
    print(counts, flush=True)
