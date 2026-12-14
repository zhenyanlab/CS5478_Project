import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from contact_trigger_expert import consecutive_free, delayed_tick, first_free, fork, hold_action, st


def test_first_free_requires_impact_and_airborne_separation():
    rows=np.array([[0,0,0,0],[1,0,1,0],[0,0,0,0],[0,0,0,0],[1,0,0,0]])
    assert first_free(rows)==3
    assert consecutive_free(rows[2:])==2
    rows[1,1]=1
    with pytest.raises(ValueError):
        first_free(rows)


def test_sensor_hook_preserves_trajectory_and_visits_all_physics_ticks():
    sim,_=st.make_cylinder_sim()
    branch=fork(sim)
    times=[]
    st.step_legal(sim,hold_action(1))
    st.step_legal(branch,hold_action(1),after_substep=lambda s:times.append(s.data.time))
    assert len(times)==10
    np.testing.assert_allclose(np.diff(times),.002,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(sim.data.qpos,branch.data.qpos)
    np.testing.assert_array_equal(sim.data.qvel,branch.data.qvel)


def test_confirmation_rearms_after_a_brief_recontact():
    rows=np.zeros((20,4),dtype=int)
    rows[0,:3]=[1,0,1]
    rows[4,0]=1
    assert first_free(rows)==2 and delayed_tick(rows)==16
    assert delayed_tick(rows[:15]) is None
