from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import pytest
from whole_frame_data import Demonstrations


def write_sequence(folder, name, offset):
    labels = np.zeros((3, 4), np.float32)
    labels[:, 0] = np.arange(3) + offset
    frames = np.zeros((10, 256, 256, 3), np.uint8)
    frames[:, 0, 0, 0] = np.arange(10) + offset
    states = np.zeros((3, 8, 48), np.float32)
    np.savez_compressed(folder / (name + ".npz"), frames=frames, proprio=states,
                        name=name, y=labels, times=np.arange(10)*.02)


def test_batch_alignment_and_normalization(tmp_path):
    write_sequence(tmp_path, "a", 0)
    write_sequence(tmp_path, "b", 10)
    data = Demonstrations(tmp_path)
    batches = list(data.batches(4, 8))
    assert [len(y) for _, _, y in batches] == [4, 2]
    labels = []
    for frames, _, y in batches:
        labels.extend(y[:, 0])
        np.testing.assert_array_equal(frames[:, :, 0, 0, 0], y[:, :1] + np.arange(8))
    assert sorted(labels) == [0, 1, 2, 10, 11, 12]
    background, mean, scale = data.normalization()
    assert background[0, 0, 0] == pytest.approx(13/255)
    assert not mean.any()
    np.testing.assert_allclose(scale, .03)


def test_reject_duplicate_names(tmp_path):
    import shutil
    write_sequence(tmp_path, "a", 0)
    shutil.copy(tmp_path / "a.npz", tmp_path / "again.npz")
    with pytest.raises(ValueError, match="Duplicate"): Demonstrations(tmp_path)
