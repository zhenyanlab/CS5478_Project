"""Acceptance tests: real continuous physics, strict trigger, and saved model IO."""
from __future__ import annotations

import numpy as np
import pytest

from training.controlled_release import VERSION, WINDOW, accepted, curriculum, episode, windowed

CONFIG = dict(z=.65, axial_offset=0., tilt_deg=0., release_steps=3)


@pytest.fixture(scope="module")
def demonstration():
    return episode(CONFIG)


def test_expert_continuous_physics_and_close_only_control(demonstration):
    report, x, y = demonstration
    baseline, _, _ = episode(CONFIG, "close_only")
    assert report["success"]
    assert report["free_before_recovery_s"] >= .02
    assert report["continuous_bilateral_s"] >= 12
    assert report["ground_samples"] == 0
    assert len(x) == len(y) > 0
    assert x.shape[1:] == (WINDOW, 46)
    assert baseline["recovery_started"] and not baseline["success"]
    assert baseline["ground_samples"] > 0 or baseline["ground_drop"]


@pytest.mark.parametrize("field,value", [
    ("initial_bilateral", False), ("recovery_started", False),
    ("contacts_at_recovery", 1), ("free_before_recovery_s", .018),
    ("ground_samples", 1), ("ground_drop", True),
    ("continuous_bilateral_s", 11.99), ("final_bilateral", False), ("finite", False),
])
def test_reject_false_success(demonstration, field, value):
    assert not accepted({**demonstration[0], field: value})


def test_gate_prevents_early_recovery():
    def forbidden(_):
        raise AssertionError("policy called before complete detachment")
    report, x, _ = episode({**CONFIG, "release_steps": 0}, "learned", policy=forbidden)
    assert not report["success"] and not report["recovery_started"] and len(x) == 0


def test_learned_path_never_invokes_oracle(monkeypatch, demonstration):
    def forbidden(_):
        raise AssertionError("teacher leaked into learned evaluation")
    monkeypatch.setattr("training.controlled_release.teacher_action", forbidden)
    commands = iter(demonstration[2])
    report, _, labels = episode(CONFIG, "learned", policy=lambda _: next(commands))
    assert report["success"] and len(labels) == 0


def test_split_reproducibility_and_no_scene_overlap():
    assert curriculum(3101, 32) == curriculum(3101, 32)
    splits = [curriculum(seed, count) for seed, count in ((3101, 32), (4101, 8), (5101, 12))]
    ids = [c["scene_id"] for group in splits for c in group]
    configs = [(c["z"], c["axial_offset"]) for group in splits for c in group]
    assert len(ids) == len(set(ids)) and len(configs) == len(set(configs))


def test_checkpoint_reload_and_inference_window(tmp_path):
    import torch
    from models.controlled_release_policy import ReleasePolicy, load_policy
    torch.set_num_threads(1)
    model = ReleasePolicy().eval()
    history = [np.full(46, .1, np.float32), np.full(46, .2, np.float32)]
    features = windowed(history)
    np.testing.assert_array_equal(features[-1], history[-1])
    np.testing.assert_array_equal(features[0], history[0])
    path = tmp_path/"policy.pt"
    torch.save(dict(version=VERSION, window=WINDOW, model=model.state_dict()), path)
    _, predict, _ = load_policy(path)
    with torch.inference_mode():
        expected = model(torch.tensor(features)[None])[0].numpy().clip(-1, 1)
    np.testing.assert_array_equal(predict(features), expected)
    torch.save(dict(version="wrong", window=WINDOW, model=model.state_dict()), path)
    with pytest.raises(ValueError, match="incompatible"):
        load_policy(path)
