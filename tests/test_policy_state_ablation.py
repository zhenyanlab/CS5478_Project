import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from test_cylinder_state_policy import horizontal_angle, override


@pytest.mark.parametrize("mode,start,stop",[("network",0,0),("position",0,3),("velocity",3,6),("both",0,6)])
def test_replacement_only_touches_requested_cylinder_fields(mode,start,stop):
    estimated=torch.arange(16,dtype=torch.float32)[None]
    truth=100+torch.arange(15,dtype=torch.float32)[None]
    expected=estimated.clone()
    expected[:,start:stop]=truth[:,start:stop]
    torch.testing.assert_close(override(estimated,truth,mode),expected)
    torch.testing.assert_close(estimated,torch.arange(16,dtype=torch.float32)[None])


def test_direction_uses_horizontal_components():
    assert horizontal_angle([1,0,9],[-1,0,9])==180
    assert horizontal_angle([0,0,9],[-1,0,9]) is None
