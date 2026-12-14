"""Fit six consecutive feedback commands and compare matched closed-loop recoveries."""
import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from contact_trigger_expert import consecutive_free, fork, hold_action, mp, prefix, save_npz, st, write
from fit_initial_translation import apply_weights, features, initial_xyz, load_head, train_head, world_command
from moving_dataset import Monitor, carry
from post_loss import recovery_opening
from relational61 import load_model, sequence
from train_contact_policy import rollout, strict_catch

STEPS = 6
TIMES = (40, 80, 120)


def accumulated_error(errors, lengths):
    # Compare mean commanded world velocity from the trigger up to each tick.
    # Reset the running sum at episode boundaries, including short episodes.
    paths = []
    for episode in errors.split(lengths):
        ticks = torch.arange(1, len(episode) + 1, device=errors.device)[:, None]
        paths.append(episode.cumsum(0) / ticks)
    return F.smooth_l1_loss(torch.cat(paths), torch.zeros_like(errors), beta=.15)


def train(scenes, dataset, base, out, corrections=None, extra_scenes=None):
    model = load_model(base, 256)
    records = json.loads((dataset / "acceptance.json").read_text())["records"]
    original_groups = {r["group"] for r in records}
    if extra_scenes is not None:
        extra = json.loads((extra_scenes/"dataset/acceptance.json").read_text())["records"]
        assert extra and original_groups.isdisjoint(r["group"] for r in extra)
        records.extend(extra)
    rows, lengths = [], []
    for record in records:
        name = record["name"]
        is_new = record["group"] not in original_groups
        source_dataset = extra_scenes/"dataset" if is_new else dataset
        source_scenes = extra_scenes if is_new else scenes
        frames, indices, robot, actions, *_ = sequence(source_dataset, name)
        with np.load(source_dataset / "data" / (name + ".npz")) as stored:
            tick = int(stored["trigger_tick"])
        branch = prefix(source_scenes / "train" / str(record["group"]))[1][tick][0]
        n = min(STEPS, len(indices))
        images = torch.from_numpy(frames[indices[:n]])
        states = torch.from_numpy(robot[:n])
        with torch.no_grad():
            plan, _ = model(images, states)
            encoded = features(model, images, states)
        rotations = []
        with recovery_opening(10):
            for idx in range(n):
                rotations.append(branch.data.xmat[branch.ids.hand_body].reshape(3, 3).copy())
                action = hold_action(1)
                action[[0, 1, 2, 6]] = actions[idx, 0]
                st.step_legal(branch, action)
        rows.append((encoded, plan[:, 0, :3], torch.tensor(np.stack(rotations)).float(),
                     torch.from_numpy(actions[:n, 0, :3])))
        lengths.append(n)
    expert_windows = sum(lengths)
    if corrections is not None:
        groups = {r["group"] for r in records}
        manifest = json.loads((corrections/"corrections.json").read_text())
        assert {r["group"] for r in manifest} == groups
        earlier = json.loads((corrections/"base_corrections.json").read_text())
        assert {r["group"] for r in earlier} == groups
        manifest.extend(earlier)
        for record in manifest:
            for branch in record["branches"]:
                with np.load(corrections/"branches"/branch["file"]) as z:
                    assert strict_catch(z["post"], int(z["prior_free"]), True)
                    block = tuple(torch.from_numpy(z[k]) for k in ("encoded", "base", "rotation", "target"))
                assert len(block[0]) == branch["samples"] and 0 < branch["samples"] <= STEPS-branch["depth"]
                rows.append(block)
                lengths.append(branch["samples"])
        assert sum(lengths) > expert_windows
    x, original, rot, target = [torch.cat(column) for column in zip(*rows)]
    objective = partial(accumulated_error, lengths=lengths)
    history = []
    head = train_head(x, original, rot, target, sequence_loss=objective,loss_history=history)
    prediction = apply_weights(x, original, head)
    def score(cmd):
        return dict(command_mae=(cmd-target).abs().mean().item(),
                    path_loss=objective(world_command(cmd, rot)-world_command(target, rot)).item())
    out.mkdir(exist_ok=True, parents=True)
    torch.save(head, out / "six_xyz.pt")
    torch.testing.assert_close(apply_weights(x, original, load_head(out / "six_xyz.pt")), prediction)
    info = dict(groups=[r["group"] for r in records], lengths=lengths, steps=STEPS,
                training_windows=sum(lengths), expert_windows=expert_windows, correction_windows=sum(lengths)-expert_windows,
                base=str(base), before=score(original), after=score(prediction),loss_history=history)
    write(out / "training.json", info)
    print("Training", len(records), info["training_windows"], info["before"], info["after"], flush=True)


def distance_checkpoints(initial, actions, post):
    sim = fork(initial)
    measured = mujoco.MjData(sim.model)
    anchor = None
    result = {str(ms): None for ms in TIMES}
    with recovery_opening(10):
        for j in range(STEPS):
            end = 10 * (j+1)
            if len(post) < end or post[:end, 1].any():
                break
            if j < len(actions):
                command = actions[j]
            else:
                if anchor is None:
                    assert j >= 5 and post[10*j-50:10*j, 3].all()
                    anchor = sim.data.xpos[sim.ids.hand_body].copy()
                command = carry(sim, anchor)
            st.step_legal(sim, command)
            ms = (j+1)*20
            if ms in TIMES:
                measured.qpos[:] = sim.data.qpos
                mujoco.mj_kinematics(sim.model, measured)
                hand = sim.ids.hand_body
                pinch = measured.xpos[hand] + .103 * measured.xmat[hand].reshape(3, 3)[:, 2]
                result[str(ms)] = 1000 * float(np.linalg.norm(pinch - measured.xpos[sim.ids.object_body]))
    return result


def evaluate_scene(job, *, compare_six=False):
    scenes, base, previous, out, group, archive = job
    ends, snaps, before, nominal, target, start, _ = prefix(scenes / "test" / str(group), history=True)
    monitor = Monitor(nominal)
    with patch.object(mujoco, "mj_step", monitor):
        for j in range(start, start + 100):
            st.step_legal(nominal, carry(nominal, target(j)))
            if monitor.ground:
                break
    passive = bool(monitor.ground or before[:, 1].any())
    model = load_model(base, 256)
    result = {}
    for mode, tick in zip(("immediate", "delayed"), ends):
        result[mode] = {}
        if tick is None:
            result[mode] = {key: dict(triggered=False, caught=False) for key in ("first", "six")}
            continue
        prior = consecutive_free(before[:tick][::-1])
        prior_weight, prior_steps = ("six_xyz.pt", STEPS) if compare_six else ("first_xyz.pt", 1)
        for key, weights, steps in (("first", previous / prior_weight, prior_steps),
                                    ("six", out / "six_xyz.pt", STEPS)):
            if archive and key == "first":
                suffix = "_six" if compare_six else ""
                with np.load(previous / "traces" / f"{group}_{mode}{suffix}.npz") as z:
                    actions, post = z["actions"], z["post"]
                    assert prior == int(z["prior_free"])
            else:
                update = partial(initial_xyz, params=load_head(weights))
                _, actions, post = rollout(model, tick, snaps, first_xyz=update, xyz_steps=steps)
                save_npz(out / "traces" / f"{group}_{mode}_{key}.npz",
                         actions=actions, post=post, prior_free=prior)
            gaps = distance_checkpoints(snaps[tick][0], actions, post)
            caught = strict_catch(post, prior, passive)
            if archive and key == "first":
                origin = archive["results"][mode]["six" if compare_six else "first_xyz"]
                assert caught == origin["caught"]
                old_gap = origin["distance_mm"]["80"] if compare_six else origin["gap80_mm"]
                if old_gap is not None:
                    np.testing.assert_allclose(gaps["80"], old_gap, atol=1e-7)
            result[mode][key] = dict(triggered=True, caught=caught, distance_mm=gaps)
    return dict(group=group, passive_fell=passive, results=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("train", "benchmark", "fresh"))
    for name in ("scenes", "dataset", "base", "previous", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.command == "train":
        st.init(mp.Lock())
        train(a.scenes, a.dataset, a.base, a.out)
    else:
        previous = json.loads((a.previous / "evaluation.json").read_text())["records"]
        archives = {r["group"]: r for r in previous}
        groups = [r["group"] for r in json.loads((a.scenes / "primary2000.json").read_text())]
        assert len(groups) == len(set(groups))
        assert set(groups).isdisjoint(json.loads((a.out / "training.json").read_text())["groups"])
        if a.command == "fresh":
            assert len(groups) == 24 and set(groups).isdisjoint(archives)
        else:
            assert set(groups) == set(archives)
        (a.out / "traces").mkdir(exist_ok=True)
        jobs = [(a.scenes, a.base, a.previous, a.out, g, archives.get(g)) for g in groups]
        with mp.Pool(5, st.init, (mp.Lock(),)) as pool:
            records = pool.map(evaluate_scene, jobs)
        write(a.out / (a.command+".json"), records)
        print(a.command, len(records), flush=True)
