"""Unmodified scoring/controller, native full-arm renderer; no image resizing."""
import eval114
from eval114 import e,case
from predict123 import Catch
import mujoco

class NativeSensor(e.sim.Sensor):
    size=1024
    def capture(self,sim,previous):
        if self.renderer is None:
            sim.model.vis.global_.offwidth=max(1024,sim.model.vis.global_.offwidth)
            sim.model.vis.global_.offheight=max(1024,sim.model.vis.global_.offheight)
            self.renderer=mujoco.Renderer(sim.model,height=1024,width=1024)
        if self.renderer.height!=1024 or self.renderer.width!=1024:raise ValueError('reused non-native renderer')
        super().capture(sim,previous)

def setup(lock,weights):
    e.sim.init(lock)
    e.sim.Sensor=NativeSensor
    e.sim.model=Catch(weights)
