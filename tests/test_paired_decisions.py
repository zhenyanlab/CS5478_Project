import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_paired_decisions import label, share_prefix


@pytest.mark.parametrize("hold,retry,wanted", [
    (False, False, "neither"), (False, True, "retry_only"),
    (True, False, "hold_only"), (True, True, "both"),
])
def test_comparison_preserves_each_outcome(hold, retry, wanted):
    assert label(hold, retry) == wanted


def test_only_common_past_is_shared():
    rgb = np.full((10, 16, 16, 3), 30, np.uint8)
    robot = np.zeros((10, 54))
    shared = rgb[:9].copy()
    shared[0, 0, 0, 0] += 1
    rgb[9] = 200
    share_prefix(rgb, robot, (shared, robot[:9]))
    np.testing.assert_array_equal(rgb[:9], shared)
    assert (rgb[9] == 200).all()


def test_different_physical_states_or_different_images_are_rejected():
    rgb = np.zeros((9, 16, 16, 3), np.uint8)
    robot = np.zeros((9, 54))
    with pytest.raises(AssertionError):
        share_prefix(rgb, robot, (rgb, robot + 1))
    with pytest.raises(ValueError):
        share_prefix(rgb, robot, (rgb + 20, robot))
