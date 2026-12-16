"""Validate single-decision credit with real simulator pilot branches."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import sys,copy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from step130 import choose,intervention
from verify127 import verify_step,read
from branch128 import selected,select,torch
from reinforce127 import within_release
from focus129 import choose as focus_ids

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/heavy61_delivery'

@requires_archive("step130")
def test_fresh_training_draws():
    plan=read(DATA/'forecast115/plan.json')
    old=read(DATA/'branch128/training.json')['groups']
    excluded=plan['validation']+select(plan)[:1056]+selected(plan,True)+selected(plan,False)
    for pilot in (True,False):excluded+=focus_ids(plan,old,pilot)[0]
    train=choose(plan,False);pilot=choose(plan,True)
    assert len(set(train))==500 and len(set(pilot))==10
    assert not set(train).intersection(pilot)
    assert not set(train+pilot).intersection(excluded)

@requires_archive("step130")
def test_live_pilot():
    data=read(ROOT/'output/rl130/pilot-fixed.json')
    assert len(data['groups'])==10
    for row in data['groups']:verify_step(row)
    assert data['history'][0]['credited']==80<data['history'][0]['decisions']
    a=within_release(torch.tensor([x for r in data['groups'] for x in r['rewards']],dtype=torch.float),8)
    assert a.count_nonzero()==8*data['history'][0]['mixed']
    row=copy.deepcopy(next(r for r in data['groups'] if r['reference']['pivot']))
    row['grip'][0]='C'+row['grip'][0][1:]
    with pytest.raises(AssertionError):verify_step(row)
    r=copy.deepcopy(data['groups'][0])
    r['probes'][0]=r['probes'][1]
    with pytest.raises(AssertionError):verify_step(r)

def test_single_available_action_and_end_of_contact():
    for i in range(100):
        assert intervention(i,'O',1)==0
        assert 0<=intervention(i,'OOOO',4)<4
        assert 0<=intervention(i,'OCOCCCCCCC',4)<=4
    with pytest.raises(AssertionError):intervention(0,'OC',3)

def test_credit_excludes_common_prefix_and_later_decisions(monkeypatch):
    """Exercise the real gather routine with a small, deterministic pipe fixture."""
    import branch128 as branch
    messages=[('frame',-1,0,list(range(8)),-1),('frame',-1,1,[8],-1),
              ('frame',-1,2,[9],-1)]
    for sub in range(8):
        messages.extend([('frame',sub,1,[8],1),('frame',sub,2,[10+sub],1)])
    messages.append(('done',dict(reference={'pivot':1},grip=['OCC']*8,rewards=[0,1]*4)))
    class Pipe:
        def poll(self):return bool(messages)
        def recv(self):return messages.pop(0)
        def send(self,x):pass
    class Actor:
        def __init__(self):self.trace=[]
        def batch(self,jobs):
            (tick,history,randomize),=jobs
            return [torch.zeros(7).numpy()],[(torch.tensor(history),torch.tensor(tick),
                         torch.tensor(0),torch.tensor(0),randomize)]
    monkeypatch.setattr(branch,'wait',lambda pipes,timeout:pipes)
    actor=Actor()
    _,rewards,lengths=branch.gather([Pipe()],[1],actor,False,True)
    assert rewards==[0,1]*4 and lengths==[1]*8
    assert len(actor.trace)==8
    for obs,tick,_,_,randomize in actor.trace:
        assert tick.item()==1 and randomize and obs.tolist()==list(range(1,9))
