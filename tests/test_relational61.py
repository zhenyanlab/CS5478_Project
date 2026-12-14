from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import torch
import pytest
from models.relational_catch import RelationalCatch, geometry_target, perception_loss

def test_geometry_is_relative_and_axis_is_sign_invariant():
    p=torch.zeros(2,21);p[:,6:9]=.1;p[:,18]=1
    shifted=p.clone()
    for offset in (0,6,12):shifted[:,offset:offset+3]+=3
    torch.testing.assert_close(geometry_target(p),geometry_target(shifted))
    pred=torch.cat([geometry_target(p),torch.zeros(2,1)],1)
    valid=torch.zeros(2,dtype=torch.bool);loss=perception_loss(pred,p,valid)
    pred[:,6:12]+=10;pred[:,12:15]*=-1
    torch.testing.assert_close(loss,perception_loss(pred,p,valid))

@pytest.mark.parametrize("width",[128,256])
def test_whole_image_robot_only_and_plan(width):
    torch.set_num_threads(2)
    m=RelationalCatch(width).eval()
    with torch.inference_mode():
        a,g=m(torch.zeros((1,8,256,256,3),dtype=torch.uint8),torch.zeros(1,8,54))
    assert len(m.encoder.layers)==(4 if width==128 else 6)
    assert a.shape==(1,5,4) and g.shape==(1,16) and torch.isfinite(a).all()


def test_full_arm_dataset_rejects_near_camera_frames(tmp_path):
    import json
    import numpy as np
    from relational61 import sequence
    from training.full_arm_camera import FULL_ARM_CAMERA

    (tmp_path / "camera.json").write_text(json.dumps(FULL_ARM_CAMERA))
    for folder in ("data", "labels"):
        (tmp_path / folder).mkdir()
        np.savez(tmp_path / folder / "sample.npz", name="sample")
    with pytest.raises(ValueError, match="Unexpected camera"):
        sequence(tmp_path, "sample")
