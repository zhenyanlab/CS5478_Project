from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from learn_unified_grasp import apply_action, features, loss, network, targets


def test_shared_decision_has_only_one_target_when_both_options_work():
    assert targets("retry","both",0) is None
    assert targets("retry","both",1) is None
    assert targets("hold","both",1) == 0
    assert targets("retry","both",2) == 1
    assert targets("retry","retry_only",0) == 0
    assert targets("retry","retry_only",1) == 1


def test_a_single_network_reacts_to_robot_motion_and_prior_gripper_action():
    marks=torch.zeros(8,8);pred=torch.zeros(6);history=torch.zeros(8,54)
    before=features(marks,pred,history,2)
    history[-1,33]=-1.
    history[-1,-3]=.5
    after=features(marks,pred,history,2)
    assert before.shape==after.shape==(38,) and (before!=after).sum()==2
    y=network(38)(torch.stack([before,after]))
    objective=loss(y,torch.zeros(2,4),torch.tensor([0.,1.])).mean()
    assert torch.isfinite(objective)
    objective.backward()


def test_every_tick_may_reopen_close_and_change_direction():
    base=np.zeros(7);base[6]=1
    for i in range(5):
        y=np.array([1.,-.5,2.,-1,1])
        opened=apply_action(y,base)
        assert opened[6]==-1 and 0<opened[2]<1 and opened[1]<0
        y[3]=1;y[4]=-1
        closed=apply_action(y,base)
        np.testing.assert_array_equal(closed,base)
