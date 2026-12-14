"""Match archived global views without segmentation, cropping or object coordinates."""
import time,mujoco,numpy as np
from PIL import Image
from training.visual_release import ImageHistory,read_tactile,observe_observable

class WholeHistory(ImageHistory):
    numeric_dim=48
    size=128
    def capture(self,sim,previous):
        start=time.perf_counter()
        if self.renderer is None:
            sim.model.vis.global_.offwidth=max(512,sim.model.vis.global_.offwidth)
            sim.model.vis.global_.offheight=max(512,sim.model.vis.global_.offheight)
            self.renderer=mujoco.Renderer(sim.model,height=512,width=512)
        self.renderer.update_scene(sim.data,camera=self.camera)
        rgb=self.renderer.render()
        self.frames.append(np.asarray(Image.fromarray(rgb).resize((self.size,self.size),Image.Resampling.BILINEAR)))
        _,t=read_tactile(sim.model,sim.data,sim.ids)
        robot=observe_observable(sim.model,sim.data,sim.ids,sim.fsm,t,self.hist)
        q=sim.data.qpos[sim.model.jnt_qposadr[sim.ids.arm_jnt]]
        self.proprio.append(np.r_[robot,previous,q,sim.data.qvel[sim.ids.arm_dof]].astype(np.float32))
        self.times.append(float(sim.data.time));self.capture_ms.append((time.perf_counter()-start)*1000)

class WholeHistory256(WholeHistory):
    size=256
