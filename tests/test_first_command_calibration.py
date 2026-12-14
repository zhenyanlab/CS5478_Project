import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from first_command_calibration import correct, fit_correction, speed_bins


def test_sparse_directions_and_stationary_feature():
    speeds = np.array([-51., -50., 0., 50., 51.])
    bins = speed_bins(speeds)
    np.testing.assert_array_equal(bins, [-1, 0, 0, 0, 1])
    x = np.column_stack([speeds, np.ones(5)])
    residual = np.column_stack([speeds / 100, np.ones(5), -np.ones(5)])
    params = fit_correction(x, residual, bins)
    cmd = np.tile([0., .9, -.9, -2.], (5, 1))
    updated = correct(cmd, x, params)
    assert np.isfinite(updated).all() and updated[0, 0] < 0 < updated[-1, 0]
    np.testing.assert_array_equal(updated[:, 1:], [[1., -1., -2.]] * 5)
    np.testing.assert_array_equal(cmd[:, 1], [.9] * 5)
