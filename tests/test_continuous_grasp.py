import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_timed_intercept import continuous_grip


def test_empty_close_reopens_and_pursues_for_arbitrarily_many_misses():
    grip = 1
    for _ in range(8):
        grip = continuous_grip(grip, False, False, .017, .022, True)
        assert grip == -1
        assert continuous_grip(grip, False, False, .022, .022, True) == -1
        grip = continuous_grip(grip, False, False, .026, .022, True)
        assert grip == 1


def test_distant_target_stays_open_and_a_single_touch_can_trigger_closure():
    assert continuous_grip(1, False, False, .03, .022, False) == -1
    assert continuous_grip(-1, True, False, .026, .022, False) == 1
    assert continuous_grip(-1, False, True, .026, .022, False) == 1

def test_opening_on_first_command_pairs_each_excursion_with_its_own_close():
    import numpy as np
    from evaluate_regrasp_attempts import openings
    act = np.zeros((4, 7))
    act[:, 6] = [-1, 1, -1, 1]
    widths = np.interp(np.arange(34), [0, 10, 20, 30], [40, 43, 39, 41])
    assert openings(act, widths, previous=1.) == ([1, 3], [3., 2.])

def test_confirmed_empty_reopens_every_time_without_an_attempt_limit():
    from evaluate_timed_intercept import EmptyGripConfirmation
    confirm = EmptyGripConfirmation(24)
    for _ in range(6):
        assert [confirm.apply(1., -1.) for tick in range(3)] == [1., 1., -1.]
        assert confirm.apply(-1., 1.) == 1.
    assert confirm.apply(1., -1.) == 1.
    assert confirm.apply(1., 1.) == 1.
    assert confirm.apply(1., -1.) == 1.
