"""Read whole-frame demonstration archives one sequence at a time."""
from pathlib import Path

import numpy as np


def data_directory(results):
    remote_project = Path("F:/CS5478_Project/results")
    if results.resolve() == remote_project.resolve() and Path("D:/CS5478_Data").is_dir():
        return Path("D:/CS5478_Data/whole58/data")
    return results / "whole58" / "data"


class Demonstrations:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.paths = sorted(p for p in self.directory.glob("*.npz") if not p.name.endswith(".partial.npz"))
        if not self.paths:
            raise ValueError(f"No training sequences in {directory}")
        self.names = []
        self.lengths = []
        for path in self.paths:
            with np.load(path, allow_pickle=False) as archive:
                self.names.append(str(archive["name"]))
                labels = archive["y"]
                if labels.ndim != 2 or labels.shape[1] != 4 or not len(labels):
                    raise ValueError(f"Invalid actions in {path}")
                self.lengths.append(len(labels))
        if len(set(self.names)) != len(self.names):
            raise ValueError("Duplicate demonstration name")
        self.windows = sum(self.lengths)

    def sequence(self, index):
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as archive:
            frames = archive["frames"]
            states = archive["proprio"]
            labels = archive["y"]
            count = self.lengths[index]
            if (str(archive["name"]) != self.names[index] or
                    frames.shape != (count + 7, 256, 256, 3) or frames.dtype != np.uint8 or
                    states.shape != (count, 8, 48) or labels.shape != (count, 4) or
                    not np.isfinite(states).all() or not np.isfinite(labels).all()):
                raise ValueError(f"Invalid demonstration in {path}")
            times = archive["times"]
            if times.shape != (count + 7,) or not np.allclose(np.diff(times), .02, atol=1e-9, rtol=0):
                raise ValueError(f"Invalid time steps in {path}")
        return frames, states, labels

    def normalization(self):
        frame_sum = np.zeros((256, 256, 3), dtype=np.float64)
        state_sum = np.zeros(48, dtype=np.float64)
        state_squares = np.zeros(48, dtype=np.float64)
        for index in range(len(self.paths)):
            frames, states, _ = self.sequence(index)
            frame_sum += frames[7:].sum(axis=0, dtype=np.float64)
            state_sum += states.sum(axis=(0, 1), dtype=np.float64)
            state_squares += np.square(states, dtype=np.float64).sum(axis=(0, 1))
        n = self.windows * 8
        mean = state_sum / n
        variance = (state_squares - n * mean ** 2) / (n - 1)
        return frame_sum / (255 * self.windows), mean, np.sqrt(variance.clip(min=0)).clip(min=.03)

    def batches(self, size, seed):
        if size <= 0:
            raise ValueError("Batch size must be positive")
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(self.paths))
        images, robot, target = [], [], []
        for index in indices:
            frames, states, labels = self.sequence(index)
            for step in rng.permutation(len(labels)):
                images.append(frames[step:step + 8])
                robot.append(states[step])
                target.append(labels[step])
                if len(target) == size:
                    yield np.stack(images), np.stack(robot), np.stack(target)
                    images, robot, target = [], [], []
        if target:
            yield np.stack(images), np.stack(robot), np.stack(target)
