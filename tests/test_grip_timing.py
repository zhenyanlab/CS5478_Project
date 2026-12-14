import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_grip_timing import LAST, close_probabilities, grip_command, observation


def test_grip_edit_preserves_frozen_translation_and_input():
    u=np.array([.3,-.6,.1,-.8])
    for closed,expected in ((True,1),(False,-1)):
        edited=grip_command(u,closed)
        np.testing.assert_array_equal(u[:3],edited[:3])
        assert edited[3]==expected and u[3]==-.8


def test_distribution_rewards_only_the_terminal_timing_outcome():
    logits=torch.zeros((1,2),requires_grad=True)
    probs=close_probabilities(logits)
    torch.testing.assert_close(probs,torch.tensor([[.5,.25,.25]]))
    rewards=torch.tensor([[0.,1.,0.]])
    (-(probs*rewards).sum()).backward()
    assert logits.grad[0,0]>0 and logits.grad[0,1]<0


def test_equal_outcomes_have_zero_gradient():
    logits=torch.randn(3,LAST,requires_grad=True)
    probs=close_probabilities(logits)
    torch.testing.assert_close(probs.sum(-1),torch.ones(3))
    rewards=torch.ones_like(probs)
    (probs*(rewards-rewards[:,-1:])).sum().backward()
    assert not logits.grad.any()
    assert observation(torch.zeros(256),.2,LAST//2).shape==(258,)
