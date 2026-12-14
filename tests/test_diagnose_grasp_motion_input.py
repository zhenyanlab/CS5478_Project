from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from diagnose_grasp_motion_input import substitute


@pytest.mark.parametrize("condition,mask", [
    ("visual",[0,0,0,0,0,0]), ("position",[1,1,1,0,0,0]),
    ("velocity",[0,0,0,1,1,1]), ("both",[1,1,1,1,1,1])])
def test_only_requested_motion_fields_change(condition,mask):
    pred=np.arange(6,dtype=np.float32)
    truth=pred.astype(np.float64)+10
    changed=substitute(pred,truth,condition)
    np.testing.assert_array_equal(changed,np.where(mask,truth,pred))
    assert changed.dtype==pred.dtype
    np.testing.assert_array_equal(pred,np.arange(6))
