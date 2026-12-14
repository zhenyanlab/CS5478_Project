import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_first_xyz_misses import event_ms, hybrid_action


def test_event_clock_samples_end_of_substep_and_absent_contact():
    rows = np.array([[0, 0], [1, 0], [1, 0]])
    assert event_ms(rows, 0) == 4
    assert event_ms(rows, 1) is None


def test_first_four_translation_commands_only():
    expert = np.ones((6, 7))
    network = -expert.copy()
    np.testing.assert_array_equal(hybrid_action(3, expert, network, slice(0, 3), 4),
                                  [1, 1, 1, -1, -1, -1, -1])
    np.testing.assert_array_equal(hybrid_action(4, expert, network, slice(0, 3), 4), network[4])
    np.testing.assert_array_equal(hybrid_action(4, expert, network, 6, None),
                                  [-1, -1, -1, -1, -1, -1, 1])
    assert (network == -1).all()
