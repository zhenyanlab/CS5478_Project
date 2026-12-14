import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from diagnose_reclosure_geometry import entry_phase, shifted_action


@pytest.mark.parametrize("points,label",[
    ([4],"in_gap_at_command"),([2,3],"left_before_command"),
    ([6],"entered_after_command"),([2,6],"left_then_reentered"),
    ([0,1,8],"never_entered_during_attempt")])
def test_geometry_window_excludes_old_entries_and_ground(points,label):
    samples=[{"entry":i in points} for i in range(9)]
    assert entry_phase(samples,2,4,8)==label


def test_retiming_preserves_all_motion_commands_and_the_following_opening():
    actions=np.zeros((7,7))
    actions[:,:6]=np.arange(42).reshape(7,6)
    actions[:,6]=[1,-1,-1,1,1,-1,-1]
    changed=np.stack([shifted_action(actions,i,1,2,5) for i in range(7)])
    np.testing.assert_array_equal(actions[:,:6],changed[:,:6])
    assert changed[:,6].tolist()==[1,-1,1,1,1,-1,-1] and actions[2,6]==-1
