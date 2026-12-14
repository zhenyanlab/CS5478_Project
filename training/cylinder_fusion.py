"""RGB-derived 2-D localization and synchronized robot state; no object GT inputs.

One fixed 512 camera, eight times. Each observation yields a global RGB128 and
RGB128 crop. The crop uses visible green pixels and the robot's FK grasp point.
Color detection is specific to this green-object scene, not general recognition.
"""
from collections import deque
from unittest.mock import patch
import time
import mujoco
import numpy as np
from PIL import Image
from training.visual_release import ImageHistory, WINDOW
from envs.observations.observable_obs import observe_observable
from envs.observations.tactile_reward import read_tactile

SIZE=512
NUMERIC_DIM=60
GEOMETRY_NAMES=('object_u','object_v','bbox_w','bbox_h','area','visible',
                'grasp_u','grasp_v','delta_u','delta_v','grasp_projectable','crop_side')


def project_point(scene, point, width=SIZE, height=SIZE):
    """Mono pinhole projection from the renderer calibration; NaN behind camera."""
    a,b=scene.camera
    pos=(np.asarray(a.pos)+np.asarray(b.pos))/2
    forward=(np.asarray(a.forward)+np.asarray(b.forward))/2
    forward/=np.linalg.norm(forward)
    up=(np.asarray(a.up)+np.asarray(b.up))/2
    right=np.cross(forward,up);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    delta=np.asarray(point)-pos;depth=float(delta@forward)
    if depth<=0:return np.full(2,np.nan)
    near=(a.frustum_near+b.frustum_near)/2
    top=(a.frustum_top+b.frustum_top)/2
    bottom=(a.frustum_bottom+b.frustum_bottom)/2
    center=(a.frustum_center+b.frustum_center)/2
    span=top-bottom
    return np.array([width*(.5+(float(delta@right)*near/depth-center)/(span*width/height))-.5,
                     height*(top-float(delta@up)*near/depth)/span-.5])


def green_component(rgb):
    """Largest 4-connected green component, determined only from RGB values."""
    values=np.asarray(rgb,dtype=np.int16)
    r,g,b=values[...,0],values[...,1],values[...,2]
    candidates=(g>40)&(g>r*1.35+8)&(g>b*1.25+8)
    h,w=candidates.shape
    remaining=set(np.flatnonzero(candidates).tolist());best=[]
    while remaining:
        start=remaining.pop();todo=[start];component=[start]
        while todo:
            i=todo.pop();y,x=divmod(i,w)
            for j,valid in ((i-1,x>0),(i+1,x+1<w),(i-w,y>0),(i+w,y+1<h)):
                if valid and j in remaining:
                    remaining.remove(j);todo.append(j);component.append(j)
        if len(component)>len(best):best=component
    mask=np.zeros((h,w),bool)
    if len(best)>=4:mask.flat[best]=True
    return mask


def extract_views(rgb, grasp_uv):
    """Return [128,256,3] global|crop, 12 features, and inspectable pixel metadata."""
    h,w=rgb.shape[:2];mask=green_component(rgb);ys,xs=np.where(mask)
    v=np.zeros(12,np.float32)
    uv=np.asarray(grasp_uv,dtype=float);projectable=bool(np.isfinite(uv).all())
    if projectable:v[6:8]=(uv+.5)/[w,h];v[10]=1
    points=[uv] if projectable else []
    if len(xs):
        centroid=np.array([xs.mean(),ys.mean()])
        bbox=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1])
        v[:2]=(centroid+.5)/[w,h]
        v[2:4]=(bbox[2:]-bbox[:2])/[w,h]
        v[4]=len(xs)/(w*h);v[5]=1
        if projectable:v[8:10]=(centroid-uv)/[w,h]
        points.extend([bbox[:2],bbox[2:]])
    else:centroid=bbox=None
    if points:
        points=np.asarray(points);low=points.min(0);high=points.max(0)
        side=int(np.clip(np.ceil(max(high-low)+64),128,min(w,h)))
        center=(low+high)/2
    else:side=min(w,h);center=np.array([w/2,h/2])
    xy=np.clip(np.floor(center-side/2).astype(int),0,[w-side,h-side])
    x,y=xy;v[11]=side/max(w,h)
    global_image=np.asarray(Image.fromarray(rgb).resize((128,128),Image.Resampling.BILINEAR))
    crop=np.asarray(Image.fromarray(rgb[y:y+side,x:x+side]).resize((128,128),Image.Resampling.BILINEAR))
    return np.concatenate([global_image,crop],axis=1),v,dict(mask=mask,centroid=centroid,bbox=bbox,crop=(x,y,x+side,y+side))


class CylinderFusionHistory(ImageHistory):
    numeric_dim=NUMERIC_DIM

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.geometry=deque(maxlen=WINDOW)
        self.last_debug=None

    def capture(self,sim,previous):
        started=time.perf_counter()
        if self.renderer is None:
            # Rendering size is not a dynamics parameter.
            sim.model.vis.global_.offwidth=max(SIZE,sim.model.vis.global_.offwidth)
            sim.model.vis.global_.offheight=max(SIZE,sim.model.vis.global_.offheight)
            self.renderer=mujoco.Renderer(sim.model,height=SIZE,width=SIZE)
        self.renderer.update_scene(sim.data,camera=self.camera)
        rgb=self.renderer.render().copy()
        hand=sim.data.xpos[sim.ids.hand_body]
        rotation=sim.data.xmat[sim.ids.hand_body].reshape(3,3)
        grasp_uv=project_point(self.renderer.scene,hand+rotation@np.array([0.,0.,.103]))
        # Black ablation occurs BEFORE segmentation/cropping. No color coordinates leak.
        if self.image_mode=='black':rgb=np.zeros_like(rgb)
        views,geometry,debug=extract_views(rgb,grasp_uv)
        _,tactile=read_tactile(sim.model,sim.data,sim.ids)
        robot=observe_observable(sim.model,sim.data,sim.ids,sim.fsm,tactile,self.hist)
        qadr=sim.model.jnt_qposadr[sim.ids.arm_jnt]
        state=np.concatenate([robot,previous,sim.data.qpos[qadr],sim.data.qvel[sim.ids.arm_dof]])
        self.frames.append(views);self.proprio.append(state.astype(np.float32));self.geometry.append(geometry)
        self.times.append(float(sim.data.time));self.capture_ms.append((time.perf_counter()-started)*1000)
        self.last_debug=dict(rgb=rgb,grasp_uv=grasp_uv,**debug)

    def features(self,*,record=True):
        result=super().features(record=False)
        geometry=np.stack(self.geometry)
        if self.image_mode=='repeat_latest':geometry=np.repeat(geometry[-1:],WINDOW,axis=0)
        result['proprio']=np.concatenate([result['proprio'],geometry],axis=-1)
        assert result['proprio'].shape==(8,NUMERIC_DIM)
        if record:self.examples.append(result)
        return result


def episode(*args,**kwargs):
    """Sequential adapter: preserve the existing physics, detector and success rule."""
    from training import sphere_rescue
    with patch.object(sphere_rescue,'ImageHistory',CylinderFusionHistory):
        return sphere_rescue.episode(*args,**kwargs)
