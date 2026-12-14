from types import SimpleNamespace
import numpy as np
import pytest
import torch
from training.cylinder_fusion import extract_views,green_component,project_point,CylinderFusionHistory
from models.cylinder_fusion_policy import CylinderFusionPolicy,initialize_from_image_policy
from models.sphere_rescue_policy import SphereRescuePolicy


def test_color_localization_relative_pixels_and_no_detection():
    rgb=np.zeros((512,512,3),np.uint8);rgb[200:240,300:320]=[20,160,40]
    rgb[10:12,10:12]=[20,160,40]  # smaller distractor
    views,v,d=extract_views(rgb,[300,200])
    np.testing.assert_allclose(d['centroid'],[309.5,219.5])
    np.testing.assert_allclose(v[8:10]*512,[9.5,19.5])
    assert d['mask'].sum()==800 and v[5]==1 and views.shape==(128,256,3)
    black,bv,bd=extract_views(np.zeros_like(rgb),[300,200])
    assert not black.any() and not bv[:6].any() and not bv[8:10].any()
    assert bd['centroid'] is None and bv[10]==1
    assert not green_component(np.full_like(rgb,[100,100,100])).any()


def test_projection_center_offsets_and_behind_camera():
    c=SimpleNamespace(pos=np.zeros(3),forward=np.array([0.,0.,-1.]),up=np.array([0.,1.,0.]),
        frustum_near=.1,frustum_top=.1,frustum_bottom=-.1,frustum_center=0.)
    scene=SimpleNamespace(camera=[c,c])
    np.testing.assert_allclose(project_point(scene,[0.,0.,-1.]),[255.5,255.5])
    np.testing.assert_allclose(project_point(scene,[.1,.1,-1.]),[281.1,229.9])
    assert np.isnan(project_point(scene,[0,0,1])).all()


def test_joint_and_geometry_inputs_affect_network_and_initialize_exactly():
    torch.set_num_threads(1);torch.manual_seed(42)
    model=CylinderFusionPolicy().eval();old=SphereRescuePolicy().eval()
    images=torch.randint(0,256,(1,8,128,256,3),dtype=torch.uint8);state=torch.randn(1,8,60)
    with torch.inference_mode():
        a=model(images,state)
        joints=state.clone();joints[:,:,34:48]+=1
        geometry=state.clone();geometry[:,:,48:]+=1
        assert (a-model(images,joints)).abs().max()>1e-5
        assert (a-model(images,geometry)).abs().max()>1e-5
        initialize_from_image_policy(model,old)
        torch.testing.assert_close(model(images,state),old(images[:,:,:,:128]),atol=1e-6,rtol=1e-5)
    with pytest.raises(ValueError):model(images,state[:,:,:34])


def test_eight_frames_timing_repeat_and_state_alignment():
    history=CylinderFusionHistory('repeat_latest')
    for i in range(8):
        history.frames.append(np.full((128,256,3),i,np.uint8))
        history.proprio.append(np.full(48,i,np.float32))
        history.geometry.append(np.full(12,10+i,np.float32))
        history.times.append(i*.02)
    features=history.features()
    assert features['proprio'].shape==(8,60) and len(history.examples)==1
    assert np.all(features['images']==7)
    np.testing.assert_array_equal(features['proprio'][:,0],np.arange(8))
    assert np.all(features['proprio'][:,48:]==17)
    history.times[-1]+=.01
    with pytest.raises(ValueError):history.features()


@pytest.mark.parametrize('mode',['normal','black'])
def test_real_drop_fusion_capture_and_black_has_no_color_leak(mode,tmp_path):
    from training.cylinder_fusion import episode
    cfg=dict(object_shape='cylinder',z=.67,fault_step=35,fault_steps=3,carry_velocity=[.005,0.,0.])
    r,examples,_=episode(cfg,'close_only',image_mode=mode,output=tmp_path)
    assert r['initial_bilateral'] and r['recovery_started'] and not r['success']
    assert examples and r['ground_samples']>0
    for e in examples:
        assert e['images'].shape==(8,128,256,3) and e['proprio'].shape==(8,60)
        assert np.isfinite(e['proprio']).all() and np.linalg.norm(e['proprio'][:,34:41])>0
        np.testing.assert_allclose(np.diff(e['times']),.02,atol=1e-8,rtol=0)
        if mode=='black':
            assert not e['images'].any() and not e['proprio'][:,48:54].any()
            assert not e['proprio'][:,56:58].any()


def test_fusion_manifest_fresh_test_and_restart_guard(tmp_path):
    from scripts.train_cylinder_fusion import manifest,run
    from scripts.train_original_cylinder import build_manifest
    m=manifest();old=build_manifest()
    assert len(m['train'])==32 and len(m['validation'])==12 and len(m['test'])==16
    ids={c['scene_id'] for c in m['test']}
    assert not ids&{c['scene_id'] for s in ('train','validation','test','shape_probe') for c in old[s]}
    with pytest.raises(FileExistsError):run(tmp_path,tmp_path/'does_not_exist.pt')
