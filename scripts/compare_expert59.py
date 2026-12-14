"""Replay paired actions from the identical loss state and measure the first five commands."""
import json
import multiprocessing as mp
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from brake_intercept import attempt
from controllers.recovery.action_map import map_action, AIRBORNE_V3
from heavy_expert59 import frozen_heavy
from impact_intercept import restore
from moving_dataset import fork, hold_action, rescue, st
from post_loss import recovery_opening


def replay(initial, actions, expected=None):
    sim = fork(initial)
    xyz, commands = [], []
    def position():
        hand = sim.data.xpos[sim.ids.hand_body]
        rotation = sim.data.xmat[sim.ids.hand_body].reshape(3, 3)
        return np.r_[hand + .103 * rotation[:, 2], sim.data.xpos[sim.ids.object_body]]
    xyz.append(position())
    original = st.step_legal
    def step(robot, action):
        if len(commands) < 5:
            rotation = robot.data.xmat[robot.ids.hand_body].reshape(3, 3)
            velocity = map_action(action, robot.fsm.r_des, rotation, AIRBORNE_V3)["v_world"]
            commands.append(np.r_[velocity, action[6]])
            result = original(robot, action)
            xyz.append(position())
            return result
        return original(robot, action)
    def policy(_, j):
        return actions[j] if j < len(actions) else hold_action(1)
    with patch.object(st, "step_legal", step):
        ok, _, monitor = rescue(sim, policy)
    contacts = np.array(monitor.rows)
    if expected is not None:
        np.testing.assert_array_equal(contacts, expected)
    held = len(contacts) >= 6000 and contacts[-6000:, 3].all() and not contacts[:, 1].any()
    assert bool(held) == bool(ok)
    return bool(ok), np.array(xyz), np.array(commands), contacts


def splice(teacher, model, ticks, channels):
    result = teacher.copy()
    count = min(ticks, len(result), len(model))
    result[:count, channels] = model[:count, channels]
    return result


def group_work(job):
    root, out, dataset, group = job
    test = root / dataset
    p = test / "test" / str(group)
    table = json.loads((p / "cases.json").read_text())
    search = out / dataset / "test_diagnostics"
    paired = out / dataset / "paired"
    paired.mkdir(exist_ok=True)
    records = []
    for g, k in frozen_heavy(test):
        if g != group:
            continue
        case = table[k]
        assert case["status"] == "eligible" and case["spec"]["ball_mass_kg"] == .08
        key = f"{g}_{k}"
        log = json.loads((search / (key + ".json")).read_text())
        solved = log["success"]
        if not solved:
            assert log["attempt"] == 240
        folder = root / "whole58/actions_normal" if dataset == "fresh56" else test / "actions_256"
        with np.load(folder / ("fresh_" + key + ".npz")) as z:
            model, post = z["actions"], z["post"]
            assert z["opening"] == 10 and post[:, 1].any()
        initial = restore(p, case)
        experiments = {}
        with recovery_opening(10):
            if solved:
                with np.load(search / (key + ".npz")) as z:
                    expert, expert_post = z["actions"], z["post"]
                    assert z["opening"] == 10
            else:
                _, _, expert = attempt(initial, np.array(log["x"]))
                expert, expert_post = np.array(expert), None
            caught, hand_m, cmd_m, contacts_m = replay(initial, model, post)
            assert not caught
            caught, hand_e, cmd_e, contacts_e = replay(initial, expert, expert_post)
            if solved:
                assert caught
            np.testing.assert_array_equal(hand_m[0], hand_e[0])
            if caught:
                for ticks in (1, 3, 5):
                    for name, channels in (("translation", slice(0, 3)), ("grip", slice(6, 7)), ("both", slice(None))):
                        combined = splice(expert, model, ticks, channels)
                        experiments[f"{name}_{20*ticks}"] = replay(initial, combined)[0]
        np.savez_compressed(paired / (key + ".npz"), model_xyz=hand_m, expert_xyz=hand_e,
                            model_cmd=cmd_m, expert_cmd=cmd_e)
        records.append(dict(dataset=dataset, group=g, id=k, solved=solved, caught=caught,
                            model_touched=bool(contacts_m[:np.argmax(contacts_m[:, 1]), 0].any()),
                            expert_touched=bool(contacts_e[:np.argmax(contacts_e[:, 1]) if contacts_e[:, 1].any() else len(contacts_e), 0].any()),
                            attempts=log["attempt"], swaps=experiments))
    (paired / f"group_{group}.json").write_text(json.dumps(records, indent=2))
    return dataset, group, len(records), sum(r["caught"] for r in records)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    jobs = [(root, out, name, g) for name in ("fresh56", "fresh58")
            for g in sorted({g for g, _ in frozen_heavy(root / name)})]
    with mp.Pool(6, st.init, (mp.Lock(),)) as pool:
        for row in pool.imap_unordered(group_work, jobs):
            print(row, flush=True)
