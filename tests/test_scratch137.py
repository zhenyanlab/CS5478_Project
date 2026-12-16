"""Scratch-only input boundary, relative position and revised losses, isolated deployment."""
from tests.experiment_inputs import requires_archive
import sys,subprocess,csv
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train137 import Fresh,FreshTargets,targets_world,project_grid,fingerprint,torch,np,read
from train136 import close_window,balanced_decision,velocity_loss
from train123 import NativePolicy,xy,project
from predict123 import Catch
from accept120 import verify,verify_model

ROOT=Path(__file__).resolve().parents[1]/'results/heavy61_delivery'
OUT=ROOT.parent.parent/'output/mt137'

@requires_archive("scratch137")
def test_scratch_seed_and_no_embedding():
    torch.manual_seed(1181215)
    recipe=Fresh(ROOT)
    assert recipe.from_scratch and not recipe.keep_normalization
    assert 'features' not in recipe.metadata
    assert fingerprint(recipe.model())==read(OUT/'pilot.json')['initial_digest']
    with pytest.raises(AssertionError):
        FreshTargets.initialize_probe(type('Bad',(),dict(z=np.ones(1)))(),None)

def test_lossless_global_frames():
    exp=Fresh(ROOT)
    original=torch.arange(256,dtype=torch.int16).repeat(5)*16
    result=exp.compact(original)
    assert result.dtype==torch.uint8
    torch.testing.assert_close(original.float()/4080.,result.float()/255.,rtol=0,atol=0)
    original[-1]-=1
    with pytest.raises(ValueError):exp.compact(original)

def test_reject_old_weights_and_embeddings():
    code="""from train137 import restrict_inputs,Path
restrict_inputs(Path('results/heavy61_delivery/scratch137'))
for path in ['base/catch.pt','base/model.pth','x/audit131/features.npz']:
    try:open(path,'rb')
    except RuntimeError:continue
    raise AssertionError('unprotected path')
"""
    subprocess.run([sys.executable,'-c',code],cwd=ROOT.parent.parent/'scripts',check=True)

def test_relative_xyz_and_projection():
    hand=torch.tensor([[.4,0.,.48]],dtype=torch.float64)
    rot=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]],dtype=hand.dtype)
    p=targets_world(hand,rot,torch.tensor([[.01,.02,.03]],dtype=hand.dtype))
    torch.testing.assert_close(p,torch.tensor([[[.38,.01,.613],[.4,0,.583]]],dtype=hand.dtype))
    obs=np.zeros((2,54));obs[:,48:51]=p[0].numpy()
    np.testing.assert_array_equal(xy(obs),np.round(project_grid(p)[0].numpy()*4+1.5))
    center,rotation,_=project()
    behind=torch.from_numpy(center-rotation[2]).reshape(1,1,3)
    with pytest.raises(AssertionError):project_grid(behind)

def test_preclose_and_hold_boundaries():
    u=torch.zeros(10,7)
    u[:,6]=torch.tensor([-1,1,-1,1,1,1,-1,-1,1,1])
    t=torch.tensor([0,1,2,3,4,5,0,1,2,3])
    phase=torch.tensor([-4,-3,-2,-1,0,1,-2,-1,0,1])
    m=close_window(u,t,phase)
    assert m.tolist()==[True]*4+[False]*6
    speed=torch.ones((10,3),requires_grad=True)
    velocity_loss(speed,torch.zeros_like(speed),m).backward()
    assert (speed.grad[m]>0).all() and not speed.grad[~m].any()
    assert velocity_loss(speed,speed,~torch.ones_like(m)).item()==0

def test_balanced_jaw_gradient():
    logits=torch.zeros(3,requires_grad=True)
    w=.65*5240/18953
    balanced_decision(logits,torch.tensor([0.,1.,-1.]),w).backward()
    torch.testing.assert_close(logits.grad,torch.tensor([w/4,-.65/4,0.]))
    assert logits.grad[0].item()*18953==pytest.approx(-logits.grad[1].item()*5240)

@requires_archive("scratch137")
def test_fresh_deployment():
    d=ROOT/'scratch137'
    info=verify_model(d)
    assert info['initial_digest']==read(OUT/'pilot.json')['initial_digest']
    assert info['source'] is None and list(d.glob('*.pt'))==[d/'catch.pt']
    torch.manual_seed(info['seed'])
    net=NativePolicy().eval()
    model=Catch(d/'catch.pt')
    sd=model.model.state_dict()
    assert sd.keys()==net.state_dict().keys() and not any('probe' in name for name in sd)
    for prefix in ('vision.detector','vision.motion','head.','turn.','detail.','native.','robot.','fuse.blocks.','adjust.'):
        assert any(not torch.equal(v,sd[k]) for k,v in net.named_parameters() if k.startswith(prefix))
    assert (sd['std']>0).all() and (sd['obs_scale']>0).all()
    net.load_state_dict(sd,strict=True)
    with np.load(ROOT/'native123/example.npz') as f:rgb,state,tick=[f[k] for k in ('rgb','state','step')]
    with torch.no_grad():
        expected=net(*map(torch.from_numpy,(rgb,state,tick)))[0].numpy()
        observed=model(rgb[0],state[0],int(tick[0]))
    np.testing.assert_allclose(observed,expected,atol=3e-5,rtol=0)
    with pytest.raises(ValueError):model(rgb[0],np.zeros((8,57)),0)
    with pytest.raises(ValueError):model(rgb[0,:7],state[0],0)
    verify(d)

@requires_archive("scratch137")
def test_xyz_validation_axes():
    results=read(OUT/'validation.json')
    for name in ('V135','V137'):
        a=np.loadtxt(OUT/f'{name}-xyz.csv',delimiter=',',skiprows=1,encoding='utf8')
        assert a.shape==(2774,9)
        assert set(a[:,0])==set(read(ROOT/'forecast115/plan.json')['validation'])
        d=a[:,2:5]-a[:,5:8]
        np.testing.assert_allclose(np.abs(d).mean(0),results[name]['axis_mae_mm'])
        np.testing.assert_allclose(np.linalg.norm(d,axis=1),a[:,8])
        assert a[:,8].mean()==pytest.approx(results[name]['all']['mean'][0])
