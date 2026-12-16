"""Ablation checks on a real eight-frame release; no reuse in simulation scoring."""
from pathlib import Path
import sys
import pytest
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
from train120 import Experiment,RUNS,torch,np,F,FROZEN,digest
from train118 import export
from predict114 import Catch

frozen=root/'results/heavy61_delivery/temporal119'
@pytest.fixture(scope='module')
def sample():
    torch.set_num_threads(1)
    assert digest(frozen/'catch.pt')==FROZEN
    with (frozen/'catch.pt').open('rb') as f:
        model=torch.jit.load(f,map_location='cpu').eval()
    with np.load(frozen/'example.npz') as z:
        args=tuple(torch.from_numpy(z[k]) for k in ['rgb','state','step'])
    return model,args

@pytest.mark.parametrize('name',list(RUNS))
def test_ablation_policy(name,sample,tmp_path):
    ref,args=sample
    exp=Experiment(name)
    model=exp.model().eval()
    model.load_state_dict(exp.initialize(model,ref.state_dict()),strict=True)
    assert len(model.fuse.blocks)==exp.layers
    assert model.fuse.position.shape==(1,8,exp.width)
    if not exp.high:
        torch.testing.assert_close(model(*args),ref(*args),atol=2e-5,rtol=0)
    state=torch.randn(1,8,40)
    crop=torch.randn(1,8,40)
    seq=model.fuse.sequence(state,crop)
    state[:,4:]+=2
    alt=model.fuse.sequence(state,crop)
    torch.testing.assert_close(seq[:,:4],alt[:,:4])
    assert not torch.allclose(seq[:,-1],alt[:,-1])
    model(*args)[:,:6].sum().backward()
    assert model.vision.detector[0].weight.grad.abs().sum()>0
    assert model.detail[0].weight.grad.abs().sum()>0
    for block in model.fuse.blocks:
        assert block.out.weight.grad.abs().sum()>0
    pt=tmp_path/'catch.pt'
    export(model,args,pt)
    infer=Catch(pt)
    for k in [0,5]:
        rgb=args[0][0].roll(k,0).numpy()
        obs=args[1][0].roll(k,0).numpy()
        expected=model(torch.from_numpy(rgb)[None],torch.from_numpy(obs)[None],torch.tensor([k]))[0].detach().numpy()
        np.testing.assert_allclose(infer(rgb,obs,k),expected,atol=2e-5,rtol=0)
    with pytest.raises(ValueError):infer(rgb[:-1],obs,k)
    with pytest.raises(ValueError):infer(rgb,obs[:,:53],k)

def test_high_resolution_is_used(sample):
    ref,args=sample
    exp=Experiment('vision122')
    m=exp.model().eval()
    m.load_state_dict(exp.initialize(m,ref.state_dict()))
    x=args[0].reshape(-1,256,256,3).permute(0,3,1,2).float()
    high=F.avg_pool2d(x,2)
    low=F.avg_pool2d(high,2)
    assert torch.equal(low,F.avg_pool2d(x,4))
    marks,detail=m.frames(low/255.,high/255.)
    same,blur=m.frames(low/255.,F.interpolate(low,scale_factor=2)/255.)
    assert torch.equal(marks,same)
    assert not torch.allclose(detail,blur)

@pytest.mark.parametrize("name",list(RUNS))
def test_actual_trained_policy_and_closed_loop(name,sample):
    from accept120 import verify,verify_model
    location=frozen.parent/name
    if not (location/'fit.json').exists():
        pytest.skip("Requires local depth experiment artifacts")
    info=verify_model(location)
    assert info['layers']==RUNS[name][0] and info['width']==RUNS[name][1]
    assert info['detail_grid']==(128 if RUNS[name][2] else 64)
    live=Catch(location/'catch.pt')
    reference=Experiment(name).model().eval()
    reference.load_state_dict(live.model.state_dict(),strict=True)
    _,args=sample
    action=live(args[0][0].numpy(),args[1][0].numpy(),0)
    np.testing.assert_allclose(action,reference(*args)[0].detach().numpy(),atol=3e-5,rtol=0)
    verify(location)
