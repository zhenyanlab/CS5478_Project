from types import SimpleNamespace

import numpy as np
import torch

from training.cylinder_fusion import project_point
from training.screen_motion import projection_matrix,project_motion,screen_motion_loss


def calibration():
    cam=SimpleNamespace(pos=np.array([.15,.02,-.1]),forward=np.array([0.,0.,1.]),
        up=np.array([0.,1.,0.]),frustum_near=.01,frustum_top=.005,
        frustum_bottom=-.006,frustum_center=.0003)
    return SimpleNamespace(camera=(cam,cam))


def test_projection_and_derivative_match_simulator_camera():
    scene=calibration()
    p=np.array([.23,.12,1.5]);v=np.array([.4,-.1,.2])
    uv,speed=project_motion(projection_matrix(scene).double(),torch.tensor(p),torch.tensor(v))
    np.testing.assert_allclose(uv.numpy(),project_point(scene,p,256,256),atol=2e-5)
    expected=(project_point(scene,p+1e-5*v,256,256)-project_point(scene,p-1e-5*v,256,256))/2e-5
    np.testing.assert_allclose(speed.numpy(),expected,atol=2e-5)


def test_opposite_velocity_penalty_and_moving_grasp_frame():
    matrix=projection_matrix(calibration())
    physical=torch.zeros(1,21)
    physical[:,2]=physical[:,8]=1.5
    physical[:,3]=.3;physical[:,9]=.8
    correct=torch.zeros(1,16);correct[:,3]=.5
    pos=physical[:,6:9];vel=physical[:,9:12]
    history=torch.stack([project_motion(matrix,pos-(7-i)*.02*vel,vel)[0] for i in range(8)],1)
    assert screen_motion_loss(matrix,correct,physical,history)<1e-8
    opposite=correct.clone();opposite[:,3]=-1.1;opposite.requires_grad_()
    loss=screen_motion_loss(matrix,opposite,physical,history);loss.backward()
    assert loss>1. and opposite.grad[0,3]<0
    assert screen_motion_loss(matrix,opposite,physical,torch.full_like(history,float("nan")))==0
