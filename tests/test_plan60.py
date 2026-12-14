from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from plan60 import targets, plan_loss, Planner
from models.whole_frame import WholeFrame


def test_horizon_labels_stay_in_episode_and_padding_is_masked():
    actions = np.arange(24, dtype=np.float32).reshape(6,4)
    y, valid = targets(actions)
    np.testing.assert_array_equal(y[1],actions[1:])
    assert valid.sum(axis=1).tolist()==[5,5,4,3,2,1]
    pred=torch.zeros_like(torch.from_numpy(y))
    result=plan_loss(pred,torch.from_numpy(y),torch.from_numpy(valid),5)
    y[~valid]=100000
    torch.testing.assert_close(result,plan_loss(pred,torch.from_numpy(y),torch.from_numpy(valid),5))


def test_one_step_matches_previous_loss():
    torch.manual_seed(1)
    pred=torch.randn(11,5,4);y=torch.randn_like(pred)
    valid=torch.ones(11,5,dtype=torch.bool)
    expected=F.smooth_l1_loss(pred[:,0,:3],y[:,0,:3],beta=.1)
    expected+=.2*F.binary_cross_entropy_with_logits(pred[:,0,3],(y[:,0,3]>0).float())
    torch.testing.assert_close(plan_loss(pred,y,valid,1),expected)


def test_initial_plan_reproduces_base_action():
    torch.set_num_threads(1)
    model=WholeFrame(128).eval()
    tokens=torch.randn(2,8,128)
    with torch.no_grad():
        expected=model.out(model.encoder(tokens)[:,-1])
        plans=Planner(model).eval()(tokens)
    torch.testing.assert_close(plans,expected[:,None].expand_as(plans),atol=1e-6,rtol=1e-5)
