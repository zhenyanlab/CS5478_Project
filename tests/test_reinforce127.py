"""Terminal-only rewards, clipped PPO, actuator constraints and actual native export."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reinforce127 import (torch,np,command,binary_reward,surrogate,advantage,select,
                          read,NativePolicy,Actor,SIGMA,TEMP)
from accept120 import verify,verify_model
from predict123 import Catch
BASE=Path(__file__).resolve().parents[1]/'results/heavy61_delivery'

def test_no_partial_credit():
    c=np.zeros((501,4),int);c[:,3]=1
    stat=dict(stable=True,active=True,free_ms=20,gap_mm=1.)
    assert binary_reward(stat,dict(model_hold=c))==1
    for bad in [0,1,259,500]:
        d=c.copy();d[bad,3]=0
        assert binary_reward(dict(stat,stable=False),dict(model_hold=d))==0
        with pytest.raises(AssertionError):binary_reward(stat,dict(model_hold=d))
    for kw in [dict(active=False),dict(free_ms=18),dict(gap_mm=.99)]:
        with pytest.raises(AssertionError):binary_reward(dict(stat,**kw),dict(model_hold=c))
    c[500,1]=1
    with pytest.raises(AssertionError):binary_reward(stat,dict(model_hold=c))
    assert binary_reward(dict(stable=False),{})==0

def test_actor_and_clipped_update():
    v=torch.tensor([[8.,-4.,1.,-.1,3.,1.,1.],[-1.,1.,.1,0.,0.,0.,-1.]])
    result=command(v)
    assert result.abs().max()<=1 and result[:,3:6].norm(dim=1).max()<=.550001
    assert torch.equal(result[:,6],v[:,6])
    scores=advantage(torch.tensor([1.,0.]))
    torch.testing.assert_close(scores,torch.tensor([1.,-1.]))
    assert not advantage(torch.ones(32)).any()
    sig=torch.tensor(SIGMA)
    mu=torch.zeros(2,6,requires_grad=True)
    logit=torch.zeros(2,requires_grad=True)
    sample=torch.cat((sig.repeat(2,1),torch.ones(2,1)),1)
    loss,kl=surrogate(mu,logit,mu.detach(),logit.detach(),sample,sig,scores)
    torch.testing.assert_close(kl,torch.zeros(2))
    loss.sum().backward()
    assert (mu.grad[0]<0).all() and (mu.grad[1]>0).all()
    assert logit.grad[0]<0<logit.grad[1]
    loss,kl=surrogate(mu+.5*sig,logit,mu,logit,sample,sig,scores)
    torch.testing.assert_close(loss[0]-.015*kl[0],torch.tensor(-1.15))

def test_episodes():
    plan=read(BASE/'forecast115/plan.json')
    ids=select(plan)
    assert set(ids).isdisjoint(plan['validation'])
    assert len(set(ids[:1056]))==1056
    assert set(ids[32:1056]).isdisjoint(ids[:32])

@requires_archive("reinforce127")
def test_training_matches_real_inference():
    torch.set_num_threads(1)
    with (BASE/'native16/catch.pt').open('rb') as f:
        ref=torch.jit.load(f,map_location='cpu').eval()
    net=NativePolicy().eval()
    net.load_state_dict(ref.state_dict(),strict=True)
    actor=Actor(net,'cpu')
    with np.load(BASE/'native123/example.npz') as z:
        args=tuple(torch.from_numpy(z[k]) for k in ('rgb','state','step'))
    actor(args[0][0].numpy(),args[1][0].numpy(),0)
    _,_,_,_,mu,logit,_=actor.trace[0]
    with torch.no_grad():
        y=ref(*args)
        torch.testing.assert_close(mu,y[:,:6],atol=3e-5,rtol=0)
        assert torch.equal(torch.where(logit*TEMP>=0,1.,-1.),y[:,6])

@requires_archive("reinforce127")
def test_delivered_single_file():
    torch.set_num_threads(1)
    d=BASE/'reinforce127'
    info=verify_model(d)
    assert len(list(d.glob('*.pt')))==1 and info['episodes']==1024
    catch=Catch(d/'catch.pt')
    original=Catch(BASE/'native16/catch.pt')
    source=original.model.state_dict()
    changed=catch.model.state_dict()
    assert source.keys()==changed.keys()
    for group in ['native.','vision.','fuse.blocks.','adjust.']:
        assert any(not torch.equal(source[k],v) for k,v in changed.items() if k.startswith(group))
    net=NativePolicy().eval()
    net.load_state_dict(changed,strict=True)
    with np.load(BASE/'native123/example.npz') as z:
        rgb,obs,step=[torch.from_numpy(z[k]) for k in ('rgb','state','step')]
    with torch.inference_mode():
        y=catch(rgb[0].numpy(),obs[0].numpy(),0)
        np.testing.assert_allclose(net(rgb,obs,step)[0].numpy(),y,rtol=0,atol=3e-5)
        assert not np.array_equal(y,original(rgb[0].numpy(),obs[0].numpy(),0))
    with pytest.raises(ValueError):catch(rgb[0].numpy()[:-1],obs[0].numpy(),0)
    verify(d)
