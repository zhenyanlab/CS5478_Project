"""Verify continuation sampling, attribution and exclusion of pilots and validation."""
from tests.experiment_inputs import requires_archive
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from focus129 import choose,read,selected,select
from reinforce127 import torch,within_release

ROOT=Path(__file__).resolve().parents[1]/'results/heavy61_delivery'

@requires_archive("branch128")
def test_priority_selection():
    plan=read(ROOT/'forecast115/plan.json')
    groups=read(ROOT/'branch128/training.json')['groups']
    ids,n=choose(plan,groups,False)
    pilot,_=choose(plan,groups,True)
    assert len(ids)==len(set(ids))==500 and n==324
    assert set(ids).isdisjoint(select(plan)[:1056]+selected(plan,True)+pilot+plan['validation'])
    expected={g['id'] for g in groups if sum(g['rewards']) and {'invalid','miss'}.intersection(g['kinds'])}
    assert len(expected)==n and set(ids).intersection(selected(plan,False))==expected
    assert set(pilot).isdisjoint(selected(plan,False)) and len(pilot)==10
    assert choose(plan,groups,False)==(ids,n)
    with pytest.raises(AssertionError):
        choose(plan,groups[::-1],False)

def test_two_out_of_eight():
    values=torch.tensor([0.,1.,0.,0.,0.,1.,0.,0.])
    a=within_release(values,8)
    torch.testing.assert_close(a,torch.where(values.bool(),6/7,-2/7))
    torch.testing.assert_close(a.sum(),torch.tensor(0.))
