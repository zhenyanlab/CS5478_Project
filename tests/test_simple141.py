"""Only expert motion and binary gripper supervision; matched V140 experiment."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import sys,json,ast,shutil,subprocess
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train140 import torch,np,action_losses,NativePolicy,SOURCE
from verify140 import verify_training
from predict123 import Catch
from accept120 import verify

ROOT=Path('results/heavy61_delivery')
MODEL=ROOT/'simple141'
OUT=Path('output/mt141')

def read(p):return json.loads(p.read_bytes())

def test_two_losses_and_gradients():
    p=torch.full((2,6),.1,requires_grad=True)
    jaw=torch.zeros(2,requires_grad=True)
    target=torch.zeros(2,7)
    target[:,6]=torch.tensor([-1.,1.])
    motion,timing=action_losses(p,jaw,target,torch.ones(2),torch.tensor([True,False]))
    assert motion.item()==pytest.approx(.025)
    assert timing.item()==pytest.approx(np.log(2))
    (motion+timing).backward()
    assert (p.grad>0).all()
    torch.testing.assert_close(jaw.grad,torch.tensor([.7/2.4,-.5/2.4]))

def test_correct_grip_is_preferred():
    u=torch.tensor([[0.,0.,0.,0.,0.,0.,-1.]])
    def loss(v):
        return action_losses(u[:,:6],torch.tensor([v]),u,torch.ones(1),torch.zeros(1,dtype=torch.bool))
    assert loss(-4.)[0]==0 and loss(-4.)[1]<loss(4.)[1]

def test_motion_batch_without_geometry(tmp_path):
    import hashlib
    from train140 import old_batch,xy,digest
    target=tmp_path/'forecast115'/'test'/'1.npz'
    native=tmp_path/'native123'/target.name
    for p in (target,native):p.parent.mkdir(parents=True)
    ids=np.arange(109000001,109000026)
    obs=np.zeros((25*18,54),np.float32)
    u=np.zeros((25*11,7),np.float32)
    np.savez(target,audit=np.stack((ids,np.ones_like(ids)),axis=1),obs=obs,u=u,sha=ids)
    pixels=np.zeros((len(obs),1,1,3),np.uint8)
    np.savez(native,ids=ids,centers=xy(obs),low=pixels,tile=pixels,
             checksum=hashlib.sha256(pixels.tobytes()*2).hexdigest())
    job=(tmp_path,(1,'test',digest(target)),{int(ids[0])})
    simple,=old_batch((*job,None))
    assert 'contact' not in simple and len(simple['u'])==11
    with pytest.raises(KeyError):old_batch((*job,{}))
    original,=old_batch((*job,{(ids[0],0):np.ones(13)}))
    assert original['contact'][0].all()
    for key in simple:np.testing.assert_array_equal(original[key],simple[key])

@requires_archive("simple141")
def test_matching_pilot():
    a,b=[read(Path('output')/('mt'+v)/'pilot.json') for v in ('140','141')]
    for k in ['source','cache','seed','rates','plan','prefix_excluded','repeats','parameters',
              'correction_ids','rehearsal_ids','validation_ids']:
        assert a[k]==b[k]
    assert b['loss_terms']==['motion','timing'] and not b['geometry_labels']
    assert b['history'][0]['validation']['action']==pytest.approx(a['history'][0]['validation']['action'])
    assert min(b['grad'].values())>0 and a['weights']!=b['weights']

@requires_archive("simple141")
def test_deployment_isolated(tmp_path):
    info=verify_training(MODEL)
    assert info['source']==SOURCE and list(MODEL.glob('*.pt'))==[MODEL/'catch.pt']
    sd=Catch(MODEL/'catch.pt').model.state_dict()
    before=Catch(ROOT/'track139/catch.pt').model.state_dict()
    assert set(before)==set(sd)
    for k in ['obs_scale','obs_mean','mean','std']:
        assert torch.equal(before[k],sd[k])
    for prefix in ['vision.detector','vision.motion','native.','robot.','detail.','turn.','fuse.','adjust.']:
        assert any(not torch.equal(sd[k],before[k]) for k in sd if k.startswith(prefix))
    net=NativePolicy().eval()
    net.load_state_dict(sd,strict=True)
    for src in (MODEL/'catch.pt',ROOT/'native123/example.npz',Path('scripts/predict123.py')):
        shutil.copyfile(src,tmp_path/src.name)
    with np.load(tmp_path/'example.npz') as f:
        rgb,x,t=[f[k] for k in ('rgb','state','step')]
    with torch.inference_mode():
        expected=net(*map(torch.from_numpy,(rgb,x,t)))[0].numpy()
    cmd=[sys.executable,'-I','predict123.py','catch.pt','example.npz']
    np.testing.assert_allclose(ast.literal_eval(subprocess.check_output(cmd,cwd=tmp_path).decode()),expected,atol=3e-5,rtol=0)
    deployed=Catch(tmp_path/'catch.pt')
    with pytest.raises(ValueError):deployed(rgb[0,:7],x[0],0)
    with pytest.raises(ValueError):deployed(rgb[0],np.zeros((8,57)),0)

@requires_archive("simple141")
def test_scored_trials():
    from report139 import trajectories,selection,totals,retry_check
    verify(MODEL)
    score=read(MODEL/'checked.json')
    cases=trajectories(MODEL,read(OUT/'separation.json'))
    assert len(selection(cases,'all'))==score['active']
    assert len(selection(cases,'stable'))==score['won']
    invalid,later,stable=retry_check(MODEL,OUT/'retry.json')
    assert invalid==score['counts'].get('invalid',0) and 0<=stable<=later<=invalid
    n,caught,active,won,ground,interrupted=totals(MODEL)
    assert n==256 and caught>=active==won+ground+interrupted
    assert won==score['won']+score['other_success']
    training={r['state'] for r in read(Path('output/mt140/attempts-500.json'))}
    assert not training.intersection(r['state_sha'] for r in read(MODEL/'results.json')['rows'])
