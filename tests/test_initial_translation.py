import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from fit_initial_translation import apply_weights, world_command
from controllers.recovery.action_map import AIRBORNE_V3, map_action


def test_direction_training_matches_control_mapping():
    rot=np.array([[0,0,1],[1,0,0],[0,1,0]],np.float32)
    actions=np.array([[1.2,-.3,.8],[-1.2,.3,-.8]],np.float32)
    pred=world_command(torch.tensor(actions),torch.tensor(np.stack([rot,rot])))
    for a,v in zip(actions,pred):
        expected=map_action(np.r_[a,0,0,0,1],np.eye(3),rot,AIRBORNE_V3)["v_world"]
        np.testing.assert_allclose(v.numpy(),expected,atol=1e-6)


def test_head_obeys_command_limits_without_mutating_original():
    base=torch.tensor([[.4,-.4,0.]])
    params=dict(mean=torch.zeros(2),scale=torch.ones(2),weights=torch.ones(2,3),bias=torch.zeros(3))
    torch.testing.assert_close(apply_weights(torch.ones(1,2),base,params),torch.ones(1,3))
    torch.testing.assert_close(base,torch.tensor([[.4,-.4,0.]]))
