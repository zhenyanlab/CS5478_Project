"""Offline localization verification. Segmentation/markers are labels, never policy inputs."""
import json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from training.cylinder_fusion import CylinderFusionHistory,project_point
from training import sphere_rescue
from scripts.train_original_cylinder import build_manifest


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'verification.json').exists():raise FileExistsError(out)
    checks=[];marker_errors=[];examples=[]
    class InspectHistory(CylinderFusionHistory):
        def capture(self,sim,previous):
            super().capture(sim,previous)
            if len(self.times)<8:return
            if len(self.capture_ms)%5:return
            debug=self.last_debug;rgb=debug['rgb'];mask=debug['mask']
            self.renderer.enable_segmentation_rendering()
            segmentation=self.renderer.render().copy()
            self.renderer.disable_segmentation_rendering()
            truth=(segmentation[...,0]==sim.ids.object_geom)&(segmentation[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            intersection=(truth&mask).sum();union=(truth|mask).sum()
            checks.append(dict(time=float(sim.data.time),green_pixels=int(mask.sum()),visible_object_pixels=int(truth.sum()),
                iou=float(intersection/union) if union else None,
                centroid_error_pixels=float(np.linalg.norm(np.argwhere(truth).mean(0)-np.argwhere(mask).mean(0))) if truth.any() and mask.any() else None))
            # Red calibration marker at a known empty-space point. Overlay only;
            # not in the physical model, RGB history or training observations.
            if not marker_errors:
                a,b=self.renderer.scene.camera
                cam=(np.array(a.pos)+np.array(b.pos))/2
                forward=np.array(a.forward);up=np.array(a.up);right=np.cross(forward,up)
                for dx,dy in ((-.05,.03),(0.,0.),(.04,-.04)):
                    point=cam+forward*.20+right*dx+up*dy
                    self.renderer.update_scene(sim.data,camera=self.camera)
                    scene=self.renderer.scene
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([.003,.003,.003]),point,np.eye(3).ravel(),np.array([1.,0.,0.,1.],np.float32))
                    scene.ngeom+=1
                    marked=self.renderer.render().astype(int)
                    red=(marked[...,0]>100)&(marked[...,0]>marked[...,1]*2+30)&(marked[...,0]>marked[...,2]*2+30)
                    y,x=np.where(red)
                    if len(x)<4:raise AssertionError('calibration marker invisible')
                    marker_errors.append(float(np.linalg.norm(np.array([x.mean(),y.mean()])-project_point(scene,point))))
                self.renderer.update_scene(sim.data,camera=self.camera)
        def features(self,*,record=True):
            result=super().features(record=record)
            if len(examples)<3:
                debug=self.last_debug;img=Image.fromarray(debug['rgb']);draw=ImageDraw.Draw(img)
                c=debug['centroid'];g=debug['grasp_uv']
                if c is not None:
                    draw.ellipse((c[0]-4,c[1]-4,c[0]+4,c[1]+4),outline='yellow',width=2)
                    if np.isfinite(g).all():draw.line((tuple(g),tuple(c)),fill='yellow',width=2)
                if np.isfinite(g).all():
                    draw.line((g[0]-7,g[1],g[0]+7,g[1]),fill='cyan',width=2)
                    draw.line((g[0],g[1]-7,g[0],g[1]+7),fill='cyan',width=2)
                draw.rectangle(debug['crop'],outline='white',width=1)
                draw.text((8,8),'Yellow: visible cylinder center | Cyan: robot grasp point',fill='white',stroke_width=1,stroke_fill='black')
                index=len(examples)
                img.save(out/f'location_{index}.png')
                Image.fromarray(result['images'][-1]).resize((1024,512),Image.Resampling.NEAREST).save(out/f'global_and_crop_{index}.png')
                examples.append(dict(time=float(result['times'][-1]),relative_pixels=(result['proprio'][-1,56:58]*512).tolist(),geometry=result['proprio'][-1,48:].tolist()))
            return result
    cfg=build_manifest()['train'][0]
    with patch.object(sphere_rescue,'ImageHistory',InspectHistory):
        report,_,_=sphere_rescue.episode(cfg,'close_only',output=out/'physical_counterexample',retain_examples=False)
    assert len(marker_errors)==3 and max(marker_errors)<1.5,marker_errors
    assert checks and examples
    assert all(c['iou']>.8 for c in checks if c['visible_object_pixels']>=20),checks
    result=dict(calibration_marker_errors_pixels=marker_errors,color_checks=checks,examples=examples,
        actual_drop=report['recovery_started'],success=report['success'],ground=report['ground_samples']>0,
        scope='Visible-surface centroid vs FK grasp-point: 2-D pixels only, not physical XYZ. Segmentation and overlay markers used only in offline verification.')
    (out/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
