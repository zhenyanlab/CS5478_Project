import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from dagger_compare import paired,summarize
from dagger_fit import correction
from dagger_collect import candidates


def test_only_label_at_learner_visited_state():
    actions=np.zeros((6,7))
    solution=actions.copy()
    solution[2:,:3]=.25
    solution[2:,6]=-1
    solution[3:,:3]=.6
    record=dict(commands=actions,post=np.zeros((60,4)),solution2=solution,
                x2=np.ones(206),trace2=np.zeros((60,4)))
    x,y=correction(record,2)
    assert x.shape==(206,)
    np.testing.assert_array_equal(y,[.25,.25,.25,-1.])
    record["trace2"][19,0]=1
    with pytest.raises(AssertionError):
        correction(record,2)
    record["trace2"][19,0]=0
    actions[0,1]=.1
    with pytest.raises(AssertionError):
        correction(record,2)


def test_teacher_allows_immediate_close_and_delayed_retries():
    options=list(candidates(900011,2))
    assert options==list(candidates(900011,2))
    assert any(p[1]==0 for p in options)
    assert any(p[1]>0 and p[2] is not None for p in options)


def test_paired_changes_and_exact_test():
    r=paired([False]*6,[True]*6)
    assert r==dict(gained=6,lost=0,net=6,mcnemar_exact_p=.03125)
    assert paired([True,False],[False,True])["mcnemar_exact_p"]==1
    assert paired([True],[True])["mcnemar_exact_p"]==1
    entry=dict(group=8,results=dict(baseline=dict(active=True),
               round2=dict(active=False,caught=True),control2=dict(active=True)))
    assert summarize([entry])["round2"]["lost"]==1
    with pytest.raises(AssertionError):
        summarize([entry,entry])
