"""Real Plan C simulation regression, plus rejection of false-positive demos."""
from copy import deepcopy

import pytest

from scripts.smoke_airborne_recatch import run, verify_report


@pytest.fixture(scope="module")
def actual_result(tmp_path_factory):
    return run(tmp_path_factory.mktemp("airborne_recatch"), render=False, repeats=1)


def test_airborne_recatch_and_hold(actual_result):
    report = actual_result["replays"][0]
    verify_report(report)
    assert report["root_reconstruction_error"] == 0.0
    assert actual_result["without_recovery"]["ground_drop"]
    assert actual_result["trained_policy"] is False


def test_nominal_handoff_not_mislabeled_as_success(actual_result):
    assert actual_result["precision_evaluated"] is False
    assert actual_result["SUCCESS_NEW"] is None
    assert actual_result["post_detachment_trigger_verified"] is False


@pytest.mark.parametrize("changes", [
    {"max_contact_free_s": 0.0},  # ordinary uninterrupted grasp
    {"ground_contact_samples": 1},  # picked up after reaching the ground
    {"hold_bilateral_fraction": 0.5},  # transient catch only
    {"ball_impact_observed": False},
])
def test_incomplete_task_is_rejected(actual_result, changes):
    report = deepcopy(actual_result["replays"][0])
    report.update(changes)
    with pytest.raises(AssertionError):
        verify_report(report)
