"""Visual input boundary, temporal integrity, physical regression and saved model."""
import numpy as np
import pytest
from training.controlled_release import episode
from training.visual_release import ImageHistory, VERSION

CFG=dict(z=.65,axial_offset=0.,tilt_deg=0.,release_steps=3)


@pytest.fixture(scope="module")
def demo():
    sensor=ImageHistory()
    report,x,y=episode(CFG,input_adapter=sensor)
    return sensor,report,x,y


def test_eight_real_causal_rgb_frames(demo):
    sensor,report,x,y=demo
    assert report["success"] and report["continuous_bilateral_s"]>=12.
    assert x.shape==(len(y),8,34)
    assert len(sensor.examples)==len(y)
    for example in sensor.examples:
        assert example["images"].shape==(8,128,128,3)
        assert example["images"].dtype==np.uint8
        np.testing.assert_allclose(np.diff(example["times"]),.02,atol=1e-9,rtol=0)
    first=sensor.examples[0]
    assert not np.array_equal(first["images"][0],first["images"][-1])
    assert sensor.renderer is None


def test_learned_visual_path_does_not_read_gt_vector_or_teacher(monkeypatch,demo):
    def forbidden(*args,**kwargs):raise AssertionError("privileged model input or oracle leak")
    monkeypatch.setattr("training.controlled_release.observe_airborne",forbidden)
    monkeypatch.setattr("training.controlled_release.teacher_action",forbidden)
    commands=iter(demo[3])
    sensor=ImageHistory("black")
    def predict(features):
        assert not features["images"].any()
        assert features["proprio"].shape==(8,34)
        return next(commands)
    report,_,labels=episode(CFG,"learned",policy=predict,input_adapter=sensor)
    assert report["success"] and len(labels)==0


def test_insufficient_or_nonconsecutive_history_is_rejected():
    sensor=ImageHistory()
    with pytest.raises(ValueError,match="Eight real frames"):
        sensor.features()
    for i in range(8):
        sensor.frames.append(np.zeros((128,128,3),np.uint8))
        sensor.proprio.append(np.zeros(34,np.float32))
        sensor.times.append(i*.03)
    with pytest.raises(ValueError,match="consecutive"):
        sensor.features()


def test_repeat_latest_changes_only_visual_history(demo):
    example=demo[0].examples[0]
    sensor=ImageHistory("repeat_latest")
    sensor.frames.extend(example["images"])
    sensor.proprio.extend(example["proprio"])
    sensor.times.extend(example["times"])
    changed=sensor.features()
    for frame in changed["images"]:
        np.testing.assert_array_equal(frame,example["images"][-1])
    np.testing.assert_array_equal(changed["proprio"],example["proprio"])


def test_image_network_gradients_and_checkpoint(tmp_path):
    import torch
    from models.visual_release_policy import VisualReleasePolicy,load_visual_policy
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model=VisualReleasePolicy().eval()
    assert sum(p.numel() for p in model.parameters())==1183139
    images=torch.randint(0,256,(1,8,128,128,3),dtype=torch.uint8)
    proprio=torch.randn(1,8,34)
    output=model(images,proprio)
    output.square().mean().backward()
    assert model.cnn[0].weight.grad.abs().sum()>0
    path=tmp_path/"visual.pt"
    torch.save(dict(version=VERSION,model=model.state_dict()),path)
    _,predict,_=load_visual_policy(path)
    result=predict(dict(images=images[0].numpy(),proprio=proprio[0].numpy()))
    # Compare identical inference mode: autograd and fused inference attention
    # can differ by a few float32 rounding bits despite identical weights.
    with torch.inference_mode():
        expected=model(images,proprio)[0].numpy().clip(-1,1)
    np.testing.assert_array_equal(result,expected)
    with pytest.raises(ValueError,match="expected"):
        model(images[:,:7],proprio[:,:7])
