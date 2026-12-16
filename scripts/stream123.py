"""Keep the seven overlapping, immutable camera frames resident on the GPU."""
import numpy as np
import torch
from eval123 import NativeSensor


class StreamingSensor(NativeSensor):
    prefetch = None

    def capture(self, sim, previous):
        super().capture(sim, previous)
        if self.prefetch is not None and len(self.frames) < 8:
            self.prefetch.stage(self.frames[-1], len(self.frames) - 1)

    def features(self, *, record=True):
        if record or self.image_mode != 'normal':
            return super().features(record=record)
        if len(self.frames) != 8:
            raise ValueError('Eight real frames required')
        times = np.asarray(self.times)
        if not np.allclose(np.diff(times), .02, atol=1e-8, rtol=0):
            raise ValueError('Nonconsecutive observations')
        self.queries += 1
        return dict(images=tuple(self.frames), proprio=np.stack(self.proprio), times=times)


class RollingFrames:
    """Mirror an eight-slot ring to give the unchanged policy a contiguous window."""
    def __init__(self, device):
        self.buffer = torch.empty((16, 1024, 1024, 3), dtype=torch.uint8, device=device)
        self.previous = ()
        self.staged = ()
        self.start = 0

    def _copy(self, slot, frame):
        self.buffer[slot].copy_(torch.from_numpy(frame.copy()))
        self.buffer[slot + 8].copy_(self.buffer[slot])

    def stage(self, frame, index):
        if index == 0:
            self.staged = self.previous = ()
        if index != len(self.staged) or index >= 7 or frame.flags.writeable:
            raise ValueError('Immutable consecutive pre-release frames required')
        self._copy(index, frame)
        self.staged += (frame,)

    def __call__(self, images):
        if len(images) != 8 or any(x.shape != (1024, 1024, 3) or x.dtype != np.uint8 for x in images):
            raise ValueError('Expected eight native RGB8 frames')
        if len(self.staged) == 7 and all(a is b for a, b in zip(self.staged, images)):
            self.start = 0
            indices = [7]
        elif self.previous and all(a is b for a, b in zip(self.previous[1:], images)):
            self.start = (self.start + 1) % 8
            indices = [7]
        else:
            self.start = 0
            indices = range(8)
        self.staged = ()
        for i in indices:
            slot = (self.start + i) % 8
            self._copy(slot, images[i])
        # Writable caller-owned arrays are never reused across calls.
        self.previous = tuple(images) if all(not x.flags.writeable for x in images) else ()
        return self.buffer[self.start:self.start + 8][None]
