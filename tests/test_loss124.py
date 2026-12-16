"""Loss ablation regression with real, immutable releases; no rescoring."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import json,sys,hashlib
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train124 import Contact,RUNS,torch,np,residuals,labels,Experiment
from predict123 import Catch
from accept120 import verify_model,verify
root=Path(__file__).resolve().parents[1]/'results/heavy61_delivery'

def test_signed_geometry_and_gradient():
    # Offset along the cylinder axis is not a radial error. Reversing its axis
    # cannot change either the position error or the absolute tilt penalty.
    y=torch.tensor([[.01,.012,0.,.05,0.,0.,1.,0.,1.,0.,.2,0.,0.]])
    u=torch.zeros(1,6,requires_grad=True)
    J=torch.diag(torch.tensor([.02]*3+[.04]*3))
    r,v,a=residuals(u,y,J)
    torch.testing.assert_close(r,torch.tensor([[.012,0.,0.]]))
    assert a.item()==0
    (r.square().sum()+v.square().sum()).backward()
    assert u.grad[0,0]<0 and u.grad[0,2]==0
    y[0,8:10]=torch.tensor([.8,.6])
    y2=y.clone();y2[:,4:7]*=-1
    for p,q in zip(residuals(u,y,J),residuals(u,y2,J)):
        torch.testing.assert_close(p.abs(),q.abs())
    u.grad=None
    residuals(u,y,J)[2].square().sum().backward()
    assert u.grad[0,3]>0

def test_cumulative_losses():
    c=torch.tensor([[.015,.004,.003,.01,0.,0.,1.,0.,.8,.6,.1,.2,.3]]*2)
    c[1]=0
    phase=torch.tensor([-1,0])
    b=torch.arange(2);losses=[]
    for name,weights in RUNS.items():
        pred=torch.zeros(2,6,requires_grad=True)
        hidden=torch.ones(2,24,requires_grad=True)
        obj=Contact(c,torch.zeros(2,28),phase,torch.zeros(2,7),.01*torch.eye(6),weights)
        loss=obj(b,pred,hidden,torch.tensor(.5));loss.backward()
        assert torch.isfinite(pred.grad).all() and pred.grad[0,:3].abs().sum()>0
        assert not pred.grad[1].any() and not hidden.grad[1].any()
        assert bool(hidden.grad[0,12:15].any())==bool(weights[1])
        assert bool(hidden.grad[0,15:].any())==bool(weights[2])
        assert bool(pred.grad[0,3:].any())==bool(weights[2])
        losses.append(loss.item())
    assert losses[0]<losses[1]<losses[2]

@pytest.fixture(scope='module')
def actual():
    torch.set_num_threads(1)
    plan=json.loads((root/'forecast115/plan.json').read_bytes())
    ns=[]
    for k,d,h in plan['batches']:
        file=root/'forecast115'/('prepared' if d=='local' else 'remote')/f'{k}.npz'
        with np.load(file) as z:
            audit=z['audit']
            ns.extend(audit[:,1].astype(int))
    a=labels(root,plan,np.asarray(ns))
    with np.load(root/'native123/example.npz') as z:
        obs=[torch.from_numpy(z[k]) for k in ('rgb','state','step')]
    return a,obs

@requires_archive("contact124")
def test_archive(actual):
    y,_=actual
    assert len(y)==164690 and np.isfinite(y).all()
    active=y[y[:,0]>0]
    assert len(active)==31378 and active[:,0].min()>=.002 and active[:,0].max()<=.060001
    for j in (4,7):
        np.testing.assert_allclose(np.linalg.norm(active[:,j:j+3],axis=1),1.,atol=1.e-6)
    assert np.all(y[y[:,0]==0]==0)

@requires_archive("contact124")
@pytest.mark.parametrize('name',list(RUNS))
def test_deployed(name,actual):
    y,obs=actual
    dest=root/name
    info=verify_model(dest)
    assert info['label_digest']==hashlib.sha256(y.tobytes()).hexdigest()
    assert info['calibration']['samples']==56916
    model=Catch(dest/'catch.pt')
    net=Experiment(root,name).model().eval()
    net.load_state_dict(model.model.state_dict(),strict=True)
    assert not any('probe' in k for k in model.model.state_dict())
    with torch.inference_mode():
        expected=net(*obs)[0].numpy()
        action=model(obs[0][0].numpy(),obs[1][0].numpy(),0)
        np.testing.assert_allclose(action,expected,rtol=0,atol=3e-5)
    with pytest.raises(ValueError):model(obs[0][0,:7].numpy(),obs[1][0].numpy(),0)
    verify(dest)
