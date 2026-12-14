"""Collect verified mid-recovery expert takeovers after the previous policy moves."""
import argparse
import json
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch

from compare_contact_paths import at, trial
from contact_trigger_expert import consecutive_free, fork, mp, prefix, save_npz, st, write
from feedback_intercept import attempt
from fit_initial_translation import features, initial_xyz, load_head
from natural_impacts import FULL_ARM_CAMERA
from post_loss import recovery_opening
from relational61 import Sensor, load_model
from train_contact_policy import rollout
from train_pursuit_feedback import STEPS


def training_slice(depth, n):
    if not 0 < depth < STEPS:
        raise ValueError("Takeover must follow a student action inside the training horizon")
    return slice(depth, min(STEPS, n))


@torch.inference_mode()
def encode_path(model, snaps, tick, actions, depth):
    sensor = Sensor(camera=FULL_ARM_CAMERA)
    def capture(sim, action):
        sample = fork(sim)
        mujoco.mj_forward(sample.model, sample.data)
        sensor.capture(sample, action)
    rows = []
    try:
        for t in range(tick-70, tick, 10):
            capture(*snaps[t][:2])
        sim, prev, _ = snaps[tick]
        sim = fork(sim)
        window = training_slice(depth, len(actions))
        with recovery_opening(10):
            for j, action in enumerate(actions[:window.stop]):
                capture(sim, prev)
                if j >= window.start:
                    obs = sensor.features(record=False)
                    img = torch.from_numpy(obs["images"])[None]
                    state = torch.from_numpy(obs["proprio"])[None]
                    plan, _ = model(img, state)
                    x = features(model, img, state)[0].numpy()
                    rot = sim.data.xmat[sim.ids.hand_body].reshape(3, 3).copy()
                    rows.append((x, plan[0, 0, :3].numpy(), rot.astype(np.float32), action[:3].astype(np.float32)))
                st.step_legal(sim, action)
                prev = action
    finally:
        sensor.close()
    return {key:np.stack(col) for key,col in zip(("encoded","base","rotation","target"),zip(*rows))}


def collect(job):
    root, scenes, expert, base, previous, record, bank, source = job
    group, mode = record["group"], record["mode"]
    meta = json.loads((expert/"train"/f"{group}.json").read_text())["results"][mode]
    assert meta["caught"] and meta["passive_fell"]
    ends, snaps, before, *_ = prefix(scenes/"train"/str(group), history=True)
    tick = ends[mode == "delayed"]
    assert tick == meta["tick"]
    prior = consecutive_free(before[:tick][::-1])
    sim = snaps[tick][0]
    model = load_model(base, 256)
    cb = partial(initial_xyz, params=load_head(previous/"six_xyz.pt")) if source == "six" else None
    _, student, student_post = rollout(model, tick, snaps, cb, STEPS)
    rng = np.random.default_rng([71003, group])
    candidates = [meta["params"], *[bank[i] for i in rng.permutation(len(bank))[:7]]]
    records = []
    for depth in (1, 3, 5):
        if len(student) <= depth or student_post[:depth*10,1].any():
            continue
        snap = fork(sim)
        with recovery_opening(10):
            for action in student[:depth]:
                st.step_legal(snap, action)
            for index, params in enumerate(candidates):
                _, peak, seq = attempt(snap, params)
                if peak < 4:
                    continue
                combined = [*student[:depth], *seq]
                result, actions, post, _ = trial(sim, lambda s,j: at(combined,j), prior, True)
                if not result["caught"] or len(actions) <= depth:
                    continue
                np.testing.assert_array_equal(actions[:depth], student[:depth])
                np.testing.assert_array_equal(post[:depth*10], student_post[:depth*10])
                data = encode_path(model, snaps, tick, actions, depth)
                stem = f"{group}_{depth}" if source == "six" else f"{group}_{depth}_{source}"
                path = root/"branches"/(stem+".npz")
                save_npz(path, **data, actions=actions, post=post, prior_free=prior)
                records.append(dict(file=path.name, depth=depth, samples=len(data["target"]),
                                    teacher=index, free_ms=result["free_ms"]))
                break
    return dict(group=group, mode=mode, source=source, branches=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("scenes","expert","base","previous","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--source", choices=("six", "base"), default="six")
    a = p.parse_args()
    rec = json.loads((a.expert/"dataset/acceptance.json").read_text())["records"]
    bank = [json.loads((a.expert/"train"/f"{r['group']}.json").read_text())["results"][r["mode"]]["params"] for r in rec]
    (a.out/"branches").mkdir(exist_ok=True,parents=True)
    jobs = [(a.out,a.scenes,a.expert,a.base,a.previous,r,bank,a.source) for r in rec]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        rows = pool.map(collect,jobs)
    write(a.out/("corrections.json" if a.source == "six" else "base_corrections.json"),rows)
    print("Verified takeovers",sum(len(r["branches"]) for r in rows),flush=True)
