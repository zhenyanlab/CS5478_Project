"""Regression for the short-window motion loss and exported run."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train133 import torch,vector_cost,recent_error,motion_loss

def test_no_crossing_reset_or_future():
    tick=torch.tensor([0,1,2,0,1,2,3])
    x=torch.arange(7.).reshape(-1,1).repeat(1,6)
    ref=recent_error(x,tick)
    torch.testing.assert_close(ref[:,0],torch.tensor([0.,1.,3.,3.,7.,12.,15.])/(tick+1).clamp_max(3).sqrt())
    x[:3]=9999;x[-1]=-30
    torch.testing.assert_close(ref[3:-1],recent_error(x,tick)[3:-1])

def test_loss_penalizes_drift_and_scale():
    tick=torch.arange(6)
    phase=tick-4;w=torch.ones(6);u=torch.zeros(6,7)
    a=torch.zeros(6,6);b=torch.zeros_like(a)
    a[:,0]=.2;b[:,4]=.11
    assert motion_loss(a*0,u,w,tick,phase)==0
    loss=motion_loss(a,u,w,tick,phase)
    torch.testing.assert_close(loss,motion_loss(b,u,w,tick,phase))
    c=a.clone();c[::2]*=-1
    assert motion_loss(c,u,w,tick,phase)<loss
    torch.testing.assert_close(vector_cost(c),vector_cost(a))

def test_gradient_all_steps_and_no_jaw():
    tick=torch.arange(15)
    act=torch.ones(15,6,requires_grad=True)
    cmd=torch.zeros(15,7,requires_grad=True)
    loss=motion_loss(act,cmd,torch.ones(15),tick,tick-5)
    loss.backward()
    assert (act.grad>0).all() and torch.isfinite(act.grad).all() and (cmd.grad[:,6]==0).all()

def test_contact_window_and_branch_weights():
    tick=torch.arange(15)
    pred=torch.zeros(15,6)
    pred[1:9,0]=torch.arange(1,9)/10
    cmd=torch.zeros(15,7);w=torch.ones(15)
    # Contact begins at index 5. Windows end at 2,3,4,5,6.
    windows=torch.stack([pred[j-2:j+1].sum(0)/(3**.5) for j in range(2,7)])
    ref=.65*vector_cost(pred).mean()+.35*vector_cost(windows).mean()
    torch.testing.assert_close(motion_loss(pred,cmd,w,tick,tick-5),ref)
