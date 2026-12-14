from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_active_catch import MotionReader,encode,objective,policy,split
from evaluate_active_catch import mask_motion,summary


def test_split_is_disjoint_and_never_includes_failed_or_brief_catches():
    rows=[dict(group=i,bucket=i%24,success=True,free_ms=32,max_gap_mm=2.,
               shard="remote_000.zip") for i in range(24*20)]
    a=split(rows)
    assert a==split(rows[::-1])
    merged=a["train"]+a["validation"]+a["test"]
    assert len(set(merged))==len(merged)==len(rows)
    assert [len(a[k]) for k in ("train","validation","test")]==[96,144,240]
    with pytest.raises(AssertionError):
        split(rows+rows[:1])
    for key,value in (("success",False),("free_ms",18),("max_gap_mm",.99)):
        with pytest.raises(AssertionError):
            split([dict(rows[0],**{key:value})]+rows[1:])


def test_policy_sees_motion_and_previous_grip_and_has_a_gradient_for_every_output():
    torch.manual_seed(931214)
    reader=MotionReader()
    robot=torch.zeros(3,8,54)
    robot[2,-1,33]=1
    marks=torch.zeros(3,8,8)
    marks[1,-2,0]=1
    x=encode(reader,marks,robot,torch.zeros(3))
    assert x.shape==(3,206)
    assert not torch.equal(x[0],x[1]) and not torch.equal(x[0],x[2])
    pred=policy(206)(x)
    assert pred.shape==(3,4)
    grad=torch.autograd.grad(objective(pred,torch.ones_like(pred)).mean(),pred)[0]
    assert torch.isfinite(grad).all() and (grad.abs().sum(0)>0).all()


def test_grip_counterfactual_preserves_original_jaw_signal_and_ignores_passive_catches():
    u=np.array([1.,.5,-.2,0,0,0,-1])
    np.testing.assert_array_equal(mask_motion(u),[0,0,0,0,0,0,-1])
    assert u[0]==1
    rows=[dict(results=dict(network=dict(caught=True,active=True,needed_motion=True),
                            black=dict(caught=True,active=False)))]
    result=summary(rows,["network","black"])
    assert result["black"]["network_only"]==1 and not result["black"]["active"]
    assert result["network"]["needed_motion"]==1
