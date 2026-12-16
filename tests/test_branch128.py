"""PPO branches use separate physical and observation histories and a shared initial state."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import sys,copy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from branch128 import K,GroupActor
from branch128 import selected,select,compress,torch,np,NativePolicy,read,clone_sensor,StreamingSensor
from reinforce127 import within_release
from accept120 import verify,verify_model
from predict123 import Catch
root=Path(__file__).resolve().parents[1]/'results/heavy61_delivery'

def test_only_sibling_comparisons():
    rewards=torch.tensor([0.]*K+[1.]*K+[1.]+[0.]*(K-1))
    score=within_release(rewards,K).view(-1,K)
    assert not score[:2].any()
    assert score[2,0]==1 and (score[2,1:]<0).all()
    torch.testing.assert_close(score.sum(1),torch.zeros(3))
    with pytest.raises(ValueError):within_release(rewards[:-1],K)
    with pytest.raises(ValueError):within_release(rewards,1)

def test_disjoint_training_releases():
    plan=read(root/'forecast115/plan.json')
    ids=selected(plan,False)
    assert len(ids)==len(set(ids))==1250
    assert set(ids).isdisjoint(set(select(plan)[:1056])|set(selected(plan,True))|set(plan['validation']))

def test_no_sibling_history_leak():
    s=StreamingSensor();s.times.extend(range(8))
    a=clone_sensor(s);b=clone_sensor(s)
    a.times.append(8)
    assert list(b.times)==list(s.times)==list(range(8))
    assert a.hist is not b.hist and a.frames is not b.frames
    s.close()

@requires_archive("branch128")
def test_training_pixels_and_policy():
    torch.set_num_threads(3)
    with np.load(root/'native123/example.npz') as z:
        rgb,obs,k=[torch.from_numpy(z[name]) for name in ('rgb','state','step')]
    net=NativePolicy().eval()
    with (root/'native16/catch.pt').open('rb') as stream:
        net.load_state_dict(torch.jit.load(stream,map_location='cpu').state_dict())
    actor=GroupActor(net,'cpu')
    a=[compress(x,y) for x,y in zip(rgb[0].numpy(),obs[0].numpy())]
    lo,hi=[torch.from_numpy(np.stack(v)).permute(0,3,1,2) for v in list(zip(*a))[:2]]
    with torch.no_grad():
        expected=net.extract(rgb,obs)
        for v,w in zip((lo,hi),expected):
            torch.testing.assert_close(v.float()/255.,w,atol=0,rtol=0)
        ref=net(rgb,obs,k)
        for n in [1,5,16]:
            m,j=actor.policy(lo[None].repeat(n,1,1,1,1),hi[None].repeat(n,1,1,1,1),obs.repeat(n,1,1),k.repeat(n))
            torch.testing.assert_close(m,ref[:,:6].repeat(n,1),rtol=0,atol=3e-5)
            assert torch.equal(torch.where(j>=0,1.,-1.),ref[:,6].repeat(n))

@requires_archive("branch128")
@pytest.mark.parametrize('name,episodes',[('branch128',10000),('focus129',4000),('step130',4000)])
def test_branch_deployment(name,episodes):
    torch.set_num_threads(1)
    d=root/name
    info=verify_model(d)
    assert info['episodes']==episodes and len(list(d.glob('*.pt')))==1
    model=Catch(d/'catch.pt')
    if name in ('focus129','step130'):
        source=Catch(root/'branch128/catch.pt').model.state_dict()
        current=model.model.state_dict()
        assert source.keys()==current.keys()
        for prefix in ('vision.','native.','fuse.blocks.','adjust.'):
            assert any(not torch.equal(v,source[k]) for k,v in current.items() if k.startswith(prefix))
    net=NativePolicy().eval()
    net.load_state_dict(model.model.state_dict(),strict=True)
    with np.load(root/'native123/example.npz') as z:
        rgb,obs,tick=[torch.from_numpy(z[name]) for name in ('rgb','state','step')]
    with torch.inference_mode():
        y=model(rgb[0].numpy(),obs[0].numpy(),0)
        np.testing.assert_allclose(y,net(rgb,obs,tick)[0].numpy(),rtol=0,atol=3e-5)
    with pytest.raises(ValueError):model(rgb[0,:7].numpy(),obs[0].numpy(),0)
    verify(d)
