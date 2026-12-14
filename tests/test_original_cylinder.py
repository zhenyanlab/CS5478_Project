import numpy as np
import mujoco
from envs.simulation.sphere_drop_scene import make_cylinder_sim, make_held_object_sim
from envs.simulation.ground_scene import CYL_R,CYL_HALF,CYL_M,CYL_IXX,CYL_IZZ
from training.sphere_rescue import episode


def test_original_cylinder_geometry_mass_and_inertia():
    sim,_=make_cylinder_sim()
    assert sim.model.geom_type[sim.ids.object_geom]==mujoco.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(sim.model.geom_size[sim.ids.object_geom,:2],[CYL_R,CYL_HALF])
    np.testing.assert_allclose(sim.model.body_inertia[sim.ids.object_body],[CYL_IXX,CYL_IXX,CYL_IZZ])
    assert sim.mass==CYL_M
    np.testing.assert_allclose(sim.model.geom_rgba[sim.ids.object_geom],[.15,.75,.35,1.],atol=1e-7)
    assert np.linalg.norm(sim.data.xpos[sim.ball_body]-sim.data.xpos[sim.ids.object_body])>3


def test_matched_sphere_keeps_cylinder_mass_radius_and_color():
    sim,_=make_held_object_sim('sphere',CYL_R,CYL_M,rgba=[.15,.75,.35,1.])
    assert sim.model.geom_type[sim.ids.object_geom]==mujoco.mjtGeom.mjGEOM_SPHERE
    assert sim.mass==CYL_M
    np.testing.assert_allclose(sim.model.body_inertia[sim.ids.object_body],.4*CYL_M*CYL_R**2)


def test_cylinder_drop_is_real_and_close_only_is_not_success(tmp_path):
    cfg=dict(object_shape='cylinder',z=.67,fault_step=35,fault_steps=3,carry_velocity=[.005,0.,0.])
    r,_,_=episode(cfg,'close_only',vision=False,output=tmp_path,retain_examples=False)
    assert r['object_shape']=='cylinder' and r['criterion']=='HELD_CYLINDER_RESCUE_12S'
    assert r['initial_bilateral'] and r['recovery_started'] and r['contacts_at_recovery']==0
    assert r['free_before_recovery_s']>=.02 and r['first_detachment_s']<r['recovery_start_s']
    assert not r['success'] and r['ground_samples']>0


def test_cylinder_manifest_fixes_original_properties_and_isolates_splits():
    from scripts.train_original_cylinder import build_manifest
    m=build_manifest()
    ids=[]
    for split in ('shape_probe','train','validation','test'):
        for cfg in m[split]:
            assert cfg['object_shape']=='cylinder' and cfg['radius']==CYL_R and cfg['mass']==CYL_M
            assert cfg['half_length']==CYL_HALF and cfg['object_rgba']==[.15,.75,.35,1.]
            ids.append(cfg['scene_id'])
    assert len(ids)==len(set(ids))==152
