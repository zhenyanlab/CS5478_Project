"""RGB camera adapter. No object pose/velocity or teacher outputs enter features.

Eight real chronological captures at 50 Hz, including history before recovery.
Camera is fixed in world coordinates; it never tracks the object's ground truth.
Contact-trigger and fixed hold remain the shared nonlearned experimental harness.
"""
from collections import deque
import time

import mujoco
import numpy as np

from envs.observations.observable_obs import ObservableObsState, observe_observable
from envs.observations.tactile_reward import read_tactile
from visualization.camera import mjv_camera_from_preset

VERSION = "visual_release_rgb8_v1"
IMAGE_SIZE = 128
WINDOW = 8
CAMERA = dict(lookat=[.48, 0., .48], distance=.72, azimuth=115, elevation=-15)


class ImageHistory:
    numeric_dim = 34

    def __init__(self, image_mode="normal", *, camera=None):
        if image_mode not in ("normal", "black", "repeat_latest"):
            raise ValueError(image_mode)
        self.image_mode = image_mode
        self.renderer = None
        self.camera = mjv_camera_from_preset(CAMERA if camera is None else camera)
        self.hist = ObservableObsState(.02)
        self.frames = deque(maxlen=WINDOW)
        self.proprio = deque(maxlen=WINDOW)
        self.times = deque(maxlen=WINDOW)
        self.examples = []
        self.queries = 0
        self.capture_ms = []

    def capture(self, sim, previous):
        started = time.perf_counter()
        if self.renderer is None:
            self.renderer = mujoco.Renderer(sim.model, height=IMAGE_SIZE, width=IMAGE_SIZE)
        self.renderer.update_scene(sim.data, camera=self.camera)
        rgb = self.renderer.render().copy()
        assert rgb.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and rgb.dtype == np.uint8
        _, tactile = read_tactile(sim.model, sim.data, sim.ids)
        robot = observe_observable(sim.model, sim.data, sim.ids, sim.fsm, tactile, self.hist)
        self.frames.append(rgb)
        self.proprio.append(np.concatenate([robot, previous]).astype(np.float32))
        self.times.append(float(sim.data.time))
        self.capture_ms.append((time.perf_counter()-started)*1000)

    def features(self, *, record=True):
        if len(self.frames) != WINDOW:
            raise ValueError("Eight real frames required; no repeated-frame padding")
        times = np.asarray(self.times)
        if not np.allclose(np.diff(times), .02, atol=1e-8, rtol=0):
            raise ValueError("Frames are not consecutive 20ms observations")
        result = dict(images=np.stack(self.frames), proprio=np.stack(self.proprio), times=times)
        if self.image_mode == "black":
            result["images"] = np.zeros_like(result["images"])
        elif self.image_mode == "repeat_latest":
            result["images"] = np.repeat(result["images"][-1:],WINDOW,axis=0)
        self.queries += 1
        if record:self.examples.append(result)
        return result

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
