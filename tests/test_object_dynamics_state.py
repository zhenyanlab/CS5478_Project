"""Changing contact friction must never reset an ongoing simulation state."""
import mujoco
import numpy as np
from envs.simulation.sphere_drop_scene import make_sphere_sim
from envs.simulation.object_dynamics import set_finger_object_sliding_mu,finger_pad_geom_ids


def test_sliding_friction_preserves_physical_state_and_other_materials():
    sim,_=make_sphere_sim()
    sim.data.qvel[:7]=np.linspace(-.01,.01,7)
    sim.data.time=1.234
    mujoco.mj_forward(sim.model,sim.data)
    before={k:np.array(getattr(sim.data,k),copy=True) for k in
            ("qpos","qvel","ctrl","act","mocap_pos","mocap_quat","xfrc_applied","eq_active")}
    friction=sim.model.geom_friction.copy()
    set_finger_object_sliding_mu(sim.model,sim.ids,.73,data=sim.data)
    for key,value in before.items():
        np.testing.assert_array_equal(getattr(sim.data,key),value,err_msg=key)
    assert sim.data.time==1.234
    left,right=finger_pad_geom_ids(sim.model,sim.ids)
    targets=[sim.ids.object_geom,*left,*right]
    expected=friction.copy();expected[targets,0]=.73
    np.testing.assert_array_equal(sim.model.geom_friction,expected)
