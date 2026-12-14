from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from motion_fit95 import aligned,initialize,inputs,metrics,MODES
from train_active_catch import MotionReader,encode
from evaluate_active_catch import load,policy
from pack_position_data import digest,write


def test_ground_truth_is_keyed_by_scene_and_time_and_never_test(tmp_path):
    ids=dict(train=[7],validation=[6],test=[5])
    y=np.arange(18).reshape(3,6)
    file=tmp_path/"local_train_00000.npz"
    np.savez(file,groups=[7,7],ticks=[0,1],truth=y[:2])
    np.savez(tmp_path/"remote_validation_00000.npz",groups=[6],ticks=[0],truth=y[2:])
    def check():
        return aligned(tmp_path,np.array([7,6,7]),np.array([1,0,0]),ids)
    np.testing.assert_array_equal(check(),y[[1,2,0]])
    for groups,ticks in [([7,7],[0,0]),([7,7],[1,2]),([7,5],[0,1]),([7,6],[0,1])]:
        np.savez(file,groups=groups,ticks=ticks,truth=y[:2])
        with pytest.raises(AssertionError):
            check()


def test_auxiliary_and_direct_receive_no_estimated_or_true_coordinates(monkeypatch):
    torch.manual_seed(95)
    m=MotionReader()
    marks=torch.rand(3,8,8)
    robot=torch.rand(3,8,54)
    step=torch.arange(3)
    cached=encode(m,marks,robot,step)
    expected=initialize("legacy").eval()(cached)
    torch.testing.assert_close(inputs(cached,m,"optimized"),cached)
    monkeypatch.setattr(m,"predict",lambda *_:pytest.fail("unexpected motion estimate"))
    bare=encode(m,marks,robot,step,include_motion=False)
    assert bare.shape==(3,200)
    cached[:,120:126]=float("nan")
    for mode in ("direct","auxiliary"):
        torch.testing.assert_close(inputs(cached,m,mode),bare)
        torch.testing.assert_close(initialize(mode).eval()(bare),expected,atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize("mode",MODES)
def test_saved_inference_contract(tmp_path,mode):
    m=MotionReader()
    use=mode in ("legacy","optimized")
    if not use:
        m.motion=None
    dim=206 if use else 200
    torch.save(m.state_dict(),tmp_path/"reader.pt")
    torch.save(dict(mean=torch.zeros(dim),std=torch.ones(dim),weights=policy(dim).state_dict()),tmp_path/"policy.pt")
    write(tmp_path/"fit.json",dict(input_dim=dim,include_motion=use,sha256=digest(tmp_path/"policy.pt"),
                                   reader_sha256=digest(tmp_path/"reader.pt")))
    reader,net,p=load(tmp_path)
    marks=reader.marks(torch.zeros(8,256,256,3,dtype=torch.uint8))[None]
    x=encode(reader,marks,torch.zeros(1,8,54),torch.zeros(1),include_motion=reader.motion is not None)
    assert x.shape==(1,dim)
    assert net((x-p["mean"])/p["std"]).shape==(1,4)


def test_position_and_velocity_errors_use_separate_units():
    target=torch.zeros(2,6)
    pred=torch.tensor([[.003,.004,0,0,.3,.4],[0,0,0,0,0,0]])
    r=metrics(pred,target,torch.tensor([0,1]))
    assert r["0"]["mm"]==pytest.approx(5.)
    assert r["all"]["mps"]==pytest.approx(.25)
    assert "40" not in r
