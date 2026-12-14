"""Differentiable screen-motion supervision for a world-axis grasp-relative prediction."""
import numpy as np
import torch
import torch.nn.functional as F


def projection_matrix(scene, size=256):
    a,b=scene.camera
    pos=(np.asarray(a.pos,dtype=float)+b.pos)/2
    forward=np.asarray(a.forward,dtype=float)+b.forward
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,np.asarray(a.up,dtype=float)+b.up)
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    near=(a.frustum_near+b.frustum_near)/2
    top=(a.frustum_top+b.frustum_top)/2
    bottom=(a.frustum_bottom+b.frustum_bottom)/2
    center=(a.frustum_center+b.frustum_center)/2
    focal=size*near/(top-bottom)
    cx=size*(.5-center/(top-bottom))-.5
    cy=size*top/(top-bottom)-.5
    axes=np.stack([focal*right+cx*forward,-focal*up+cy*forward,forward])
    return torch.tensor(np.column_stack([axes,-axes@pos]),dtype=torch.float32)


def project_motion(matrix,point,velocity):
    homogeneous=point@matrix[:,:3].T+matrix[:,3]
    depth=homogeneous[...,2:].clamp_min(.05)
    uv=homogeneous[...,:2]/depth
    change=velocity@matrix[:,:3].T
    speed=(change[...,:2]-uv*change[...,2:])/depth
    return uv,speed


def screen_motion_loss(matrix,geometry,physical,history):
    # World position and velocity of the moving grasp point come from robot FK.
    point=physical[:,:3]+.10*geometry[:,:3]
    velocity=physical[:,3:6]+geometry[:,3:6]
    uv,speed=project_motion(matrix,point,velocity)
    true_point,true_velocity=physical[:,6:9],physical[:,9:12]
    true_uv,true_speed=project_motion(matrix,true_point,true_velocity)
    visible=torch.isfinite(history).all(-1)&(history>=0).all(-1)&(history<256).all(-1)
    def mean(value,mask):
        mask=mask.expand_as(value)
        return torch.where(mask,value,0.).sum()/mask.sum().clamp_min(1)
    # Measure both axes in pixel displacement over one control tick.
    forecast=speed*.02
    actual=true_speed*.02
    present=visible[:,-1:]
    loss=mean(F.smooth_l1_loss(forecast,actual,reduction="none"),present)
    moving=present&(actual.abs()>=1.)
    loss=loss+.5*mean(F.relu(.5-forecast*actual.sign()),moving)
    history=history.nan_to_num()
    for lag in (1,2):
        elapsed=.02*lag
        before,_=project_motion(matrix,point-elapsed*velocity,velocity)
        true_before,_=project_motion(matrix,true_point-elapsed*true_velocity,true_velocity)
        observed=history[:,-1]-history[:,-1-lag]
        # At impact, the instantaneous velocity can legitimately disagree with
        # the preceding displacement. Use this term only where the model of
        # constant velocity fits the simulator to within one pixel per axis.
        stable=((true_uv-true_before-observed).abs()<=1.)
        mask=present&visible[:,-1-lag,None]&stable
        err=(uv-before-observed)/lag
        loss=loss+.5*mean(F.smooth_l1_loss(err,torch.zeros_like(err),reduction="none"),mask)
    return loss
