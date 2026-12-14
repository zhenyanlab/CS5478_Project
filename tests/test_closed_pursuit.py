import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_closed_pursuit import BRAKE, closed_translation, terminal_loss


def test_gripper_stays_closed_for_every_choice():
    original=np.array([.7,-.9,.3,-1.])
    for choice in range(BRAKE+1):
        for step in (0,2,3,8):
            u=closed_translation(original,step,choice)
            assert u[3]==1 and np.max(np.abs(u[:3]))<=1
            if step>=3 or choice==0:
                np.testing.assert_array_equal(u[:3],original[:3])
    np.testing.assert_array_equal(closed_translation(original,0,BRAKE)[:3],np.zeros(3))
    assert original[3]==-1


def test_binary_loss_only_rewards_the_successful_actions():
    logits=torch.zeros(2,3,requires_grad=True)
    rewards=torch.tensor([[1.,1.,1.],[0.,1.,0.]])
    terminal_loss(logits,rewards).backward()
    assert not logits.grad[0].any()
    assert logits.grad[1,1]<0 and logits.grad[1,0]>0 and logits.grad[1,2]>0
