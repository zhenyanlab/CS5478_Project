import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_pursuit_corrections import training_slice


@pytest.mark.parametrize("depth,length,expected", [(1, 12, [1,2,3,4,5]), (3, 5, [3,4]), (5, 10, [5])])
def test_only_expert_actions_inside_horizon_are_labels(depth,length,expected):
    assert list(range(length))[training_slice(depth,length)] == expected


@pytest.mark.parametrize("depth", [0, 6])
def test_rejects_takeover_without_student_or_without_correction(depth):
    with pytest.raises(ValueError):
        training_slice(depth,10)
