import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from transport_path import path_for
from impact_retry import carry_target
from post_loss import recovery_opening
import importlib
step=importlib.import_module('envs.step_legal')
from controllers.recovery.action_map import AIRBORNE_V3,TAU_SECURE,TAU_OPEN

def test_wide_lap_and_legacy():
    for omega in (-.8,.65):
        origin=np.array([.5,0,.62])
        first,path=path_for(dict(phase=.4,omega=omega,origin=origin,first=-700,tilt=.8))
        np.testing.assert_allclose(path(first),origin)
        xyz=np.array([path(j) for j in range(-510,0)])
        np.testing.assert_allclose(np.ptp(xyz,axis=0),[.25,.52,.19],atol=.001)
        assert np.linalg.norm(np.diff(xyz,axis=0),axis=1).min()>.001
    np.testing.assert_allclose(carry_target(0,0,1),[.555,0,.64+.055*np.cos(.4)])

def test_opening_only_and_restoration():
    def command(a):
        return step.map_action(np.r_[np.zeros(6),a],np.eye(3),np.eye(3),AIRBORNE_V3)['tau']
    assert command(-1)==TAU_OPEN
    with pytest.raises(RuntimeError):
        with recovery_opening(10):
            assert command(-1)==10 and command(1)==TAU_SECURE
            raise RuntimeError
    assert command(-1)==TAU_OPEN
    with pytest.raises(ValueError):
        with recovery_opening(100):pass
