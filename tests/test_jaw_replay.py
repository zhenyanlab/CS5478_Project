import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from feedback_intercept import HIGH, LOW, feedback
from jaw_replay import Jaw, clearance, st


def test_cylinder_and_finite_pad_volume():
    half = [.0085,.02,.0085]
    def distance(x):
        return clearance(half,[x,0,0],np.eye(3),[.018,.03])
    assert distance(0) <= 1.e-8
    assert distance(.02) < 0
    assert distance(.0265) > 1.e-8
    assert distance(.04) > .01
    sideways = np.array([[0,0,1],[0,1,0],[-1,0,0]])
    assert clearance(half,[.032,0,0],sideways,[.018,.03]) < 0


def test_measurement_does_not_perturb_physics_and_controller_uses_legal_actions():
    sim,_ = st.make_cylinder_sim()
    before=sim.data.qpos.copy()
    jaw=Jaw(sim)
    assert len(jaw.pairs)==5
    assert np.isfinite(jaw.measure()["center_mm"])
    cmd,closed=feedback(sim,(LOW+HIGH)/2,False,True)
    assert closed and cmd[6]==1 and np.max(abs(cmd))<=1
    np.testing.assert_array_equal(sim.data.qpos,before)
