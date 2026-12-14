import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_contact_policy as policy
from train_pursuit_feedback import accumulated_error


def test_velocity_error_resets_between_demonstrations():
    err = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
    expected = torch.tensor([[1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    torch.testing.assert_close(accumulated_error(err, [2, 1]),
                               F.smooth_l1_loss(expected, torch.zeros_like(expected), beta=.15))


def test_feedback_uses_current_observation_for_six_ticks(monkeypatch):
    class Sensor:
        def __init__(self, **kwargs):
            self.index = 0

        def capture(self, sim, action):
            self.index += 1

        def features(self, **kwargs):
            return dict(images=np.array([self.index]), proprio=np.array([self.index]))

        def close(self):
            pass

    sim = SimpleNamespace(model=None, data=None)
    monkeypatch.setattr(policy, "Sensor", Sensor)
    monkeypatch.setattr(policy, "fork", lambda sim: sim)
    monkeypatch.setattr(policy.mujoco, "mj_forward", lambda *args: None)
    monkeypatch.setattr(policy, "rescue", lambda sim, fn: (
        False, [fn(sim, j) for j in range(8)], SimpleNamespace(rows=[])))
    def base(images, robot):
        return torch.zeros(1, 1, 4), None

    observed = []
    def adapter(model, images, robot, plan):
        observed.append(int(images.item()))
        return torch.ones(1, 3)

    snaps = {tick: (sim, np.zeros(7), False) for tick in range(0, 80, 10)}
    _, actions, _ = policy.rollout(base, 70, snaps, adapter, xyz_steps=6)
    assert observed == list(range(8, 14))
    assert (actions[:6, :3] == 1).all() and (actions[6:, :3] == 0).all()
    assert (actions[:, 6] == 1).all()

def test_paired_distances_handle_landing_before_checkpoint():
    from summarize_pursuit_feedback import summarize

    def observation(d, caught=False):
        return dict(caught=caught, distance_mm={"40": 15, "80": 10, "120": d})
    pairs = [dict(first=observation(20), six=observation(15, caught=True)),
             dict(first=observation(None), six=observation(10))]
    result = summarize(pairs)
    assert result["n"] == 2 and result["gained"] == 1
    assert result["distance_mm"]["120"] == dict(n=1, first=20, six=15, paired_change=-5, nearer=1)
