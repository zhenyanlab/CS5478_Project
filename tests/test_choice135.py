"""V135 jaw supervision: schedule identity, train-only priors and causal decision loss."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import sys,pytest,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check134 import ROOT,read,load_labels
from train135 import choices,decision,preference,torch,np
from label134 import schedule

def test_reopen_continue_and_reset():
    m=np.array([[1,0],[1,1],[1,2],[1,3],[2,0],[2,1],[2,2]])
    prev=np.array([1,-1,1,-1,1,1,-1])
    y=np.array([[0,1,0],[1,0,-1],[1,-1,-1],[-1,-1,-1],[0,1,-1],[1,-1,-1],[-1,-1,-1]])
    x=choices(m,prev,y)
    np.testing.assert_array_equal(x,[[-1,-1,1],[0,1,-1],[0,-1,1],[1,-1,-1],[-1,-1,1],[-1,-1,1],[1,-1,-1]])
    with pytest.raises(AssertionError):choices(m,np.full(7,-1),y)
    with pytest.raises(AssertionError):choices(m[[0,2]],prev[[0,2]],y[[0,2]])

def test_jaw_loss_sign_and_ambiguity():
    opts=torch.tensor([[0.,1.,-1.],[1.,-1.,0.],[0.,-1.,1.],[1.,1.,-1.],[0.,-1.,0.],[-1.,1.,-1.],[1.,-1.,-1.]])
    p=preference(opts)
    assert p.tolist()==[0,1,0,-1,-1,-1,-1]
    logits=torch.zeros(7,requires_grad=True)
    decision(logits,p).backward()
    assert logits.grad.sign().tolist()==[1,-1,1,0,0,0,0]
    assert decision(logits[3:],p[3:]).item()==0

@requires_archive("choice135")
def test_all_schedules_join_exact_physics_audit():
    m,jaw,v,y,a=load_labels()
    prev=np.where(m[:,1]==0,1,np.roll(jaw,1))
    with np.load(ROOT/'audit131/features.npz') as f:np.testing.assert_array_equal(f['robot'][:,-1,33],prev)
    x=choices(m,prev,y)
    detail={}
    for row in a:
        detail.setdefault(int(row[0]),[]).append(row)
    starts=np.flatnonzero(m[:,1]==0)
    for start,end in zip(starts,np.r_[starts[1:],len(m)]):
        original=tuple(jaw[start:end]);n=len(original)
        tested={schedule(original,int(r[1]),int(r[2])):int(r[4]) for r in detail[m[start,0]]}
        for t in range(n):
            # Independent lookup of the entire jaw sequence in the physical replay table.
            now=original[:t]+(1,)*(n-t)
            assert x[start+t,0]==tested.get(now,-1)
            after=[original[:t]+(-1,)*h+(1,)*(n-t-h) for h in (1,2,3) if t+h<n]
            later=max((tested[k] for k in after),default=-1)
            opened=t>0 and original[t-1]<0
            assert tuple(x[start+t,1:])==((later,-1) if opened else (-1,later))
    assert hashlib.sha256(x.tobytes()).hexdigest()=='a0e10c15e7c368ee941a3d1c7bc38a0cb70a75b9f7f451e53eb9ddd3a1686a84'

@requires_archive("choice135")
def test_selected_training_run():
    m,jaw,v,y,a=load_labels()
    x=choices(m,np.where(m[:,1]==0,1,np.roll(jaw,1)),y)
    directory=ROOT/'choice135'
    info=read(directory/'fit.json')
    p=preference(torch.tensor(x,dtype=torch.float32)).numpy()
    assert info['decisive']==[[int((p[mask]==j).sum()) for j in (0,1)] for mask in (~v,v)]
    with np.load(directory/'timing.npz') as f:
        np.testing.assert_array_equal(f['options'],x[v])
        np.testing.assert_array_equal(f['target'],y[v])
        np.testing.assert_array_equal(f['meta'],m[v])
        np.testing.assert_allclose(f['priors'],(x[~v]==1).sum(0)/(x[~v]>=0).sum(0))
        probability=f['estimates'].astype(float)
        assert np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all()
        keep=x[v]>=0
        bce=-np.log(np.where(x[v]==1,probability,1-probability)[keep]).mean()
        assert bce==pytest.approx(info['history'][info['best']]['choice_bce'],abs=1.e-5)
