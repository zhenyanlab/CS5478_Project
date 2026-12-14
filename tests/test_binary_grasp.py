import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_binary_grasp import adjust, counts, first_event


def contact(robot=0,ground=0,bilateral=0):
    return [robot,ground,0,bilateral]


@pytest.mark.parametrize("rows,expected",[
    ([],None),
    ([contact(),contact(robot=1)],None),
    ([contact(robot=2,bilateral=1),contact(),contact(ground=1)],(0,True)),
    ([contact(robot=1),contact(ground=1),contact(robot=2,bilateral=1)],(1,False)),
    ([contact(),contact(ground=1,bilateral=1)],(1,False)),
    ([contact(robot=1),contact(robot=2,bilateral=1)],(1,True)),
])
def test_airborne_grasp_scoring(rows,expected):
    assert first_event(rows)==expected


def test_equal_totals_ignore_how_the_arm_moved():
    rows=[dict(results={mode:{"0":{"reward":int(mode=="immediate")},"1":{"reward":int(mode=="delayed")}}
                        for mode in ("immediate","delayed")})]
    assert counts(rows,[0,1])=={0:1,1:1}


def test_output_scaling_preserves_the_input():
    original=np.array([.2,-.3,.4,-.1])
    np.testing.assert_allclose(adjust(0,original,scale=.5,threshold=-.4),[.1,-.15,.2,.3])
    np.testing.assert_allclose(adjust(6,original,scale=.5,threshold=-.4),[.2,-.3,.4,.3])
    np.testing.assert_allclose(original,[.2,-.3,.4,-.1])

def test_binary_rewards_only_lend_credit_to_different_outcomes():
    from learn_terminal_grasp import advantages
    np.testing.assert_array_equal(advantages([0,0,0,0]),np.zeros(4))
    np.testing.assert_array_equal(advantages([1,1,1,1]),np.zeros(4))
    np.testing.assert_allclose(advantages([0,1,0,0]),[-1/3,1,-1/3,-1/3])

def test_unfinished_trace_is_not_an_ordinary_miss():
    from train_binary_grasp import score_episode
    with pytest.raises(ValueError):
        score_episode([contact()])
    assert score_episode([contact()]*10000)==(9999,False,True)
