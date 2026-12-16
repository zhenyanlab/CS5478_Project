from tests.experiment_inputs import requires_archive
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train139 import torch,tracking,approach_labels,future_sum

def example():
    phase=torch.tensor([-6,-5,-4,-3,-2,-1,0,1,-2,-1,0])
    tick=torch.tensor([0,1,2,3,4,5,6,7,0,1,2])
    rot=torch.eye(3).repeat(len(phase),1,1)
    c=torch.zeros(len(phase),13)
    m=(phase<0)&(phase>=-3)
    c[m,0]=(-phase[m].float()*.020-.008)
    c[m,6]=1
    c[m,8]=1
    return c,rot,tick,phase

def test_extended_geometry():
    c,r,t,p=example()
    r[1]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    dt,axis,jaw,rad=approach_labels(c,r,t,p)
    torch.testing.assert_close(dt*1000,torch.tensor([0.,92,72,52,32,12,0,0,32,12,0]))
    torch.testing.assert_close(jaw[1],torch.tensor([1.,0.,0.]))
    assert not rad.any()
    c[3,8]=0
    with pytest.raises(AssertionError):approach_labels(c,r,t,p)

def test_no_crossing_and_partial_step():
    c,r,t,p=example()
    dt=approach_labels(c,r,t,p)[0]
    inc=(dt/.020).clamp(0.,1.)[:,None]
    inc[8:]*=100
    total=future_sum(inc,p)
    torch.testing.assert_close(total[1:6,0],torch.tensor([4.6,3.6,2.6,1.6,.6]))
    assert total[8,0].item()==pytest.approx(160.)

def test_turn_and_translation_gradients():
    c,r,t,p=example()
    lab=approach_labels(c,r,t,p)
    d=torch.full((len(p),6),.25,requires_grad=True)
    mat=torch.eye(6)*.02
    early,pos,both=tracking(d,mat,r,p,lab)
    assert early>0 and pos>0 and both>0
    g=torch.autograd.grad(early,d,retain_graph=True)[0]
    assert g[1:4,3:].abs().sum()>0 and not g[:,:3].any()
    h=torch.autograd.grad(pos,d,retain_graph=True)[0]
    assert h[4:6,:3].abs().sum()>0 and not h[1:4].any()
    both.backward()
    assert d.grad[1:6,:3].norm()>0 and d.grad[1:6,3:].norm()>0
    assert not d.grad[(p>=0)|(p< -5)].any()
    assert all(x==0 for x in tracking(d*0,mat,r,p,lab))

@requires_archive("track139")
def test_pilot_kept_timing_labels():
    import json,numpy as np
    f=json.loads(Path('output/mt139/pilot.json').read_bytes())
    assert f['pilot'] and f['tracking_counts']==[463,263,200] and f['aux_outputs']==43
    for row in f['history']:
        assert all(np.isfinite(row[k]) for k in ['lead_bce','choice_bce','early_turn','track_position','track_joint'])

def test_geometry_separates_cylinder_and_jaw():
    from report139 import decompose
    a=dict(jaw=[0,1,0],axis=[0,0,1])
    b=dict(jaw=[0,1,0],axis=[0,.5,3**.5/2])
    hand,obj=decompose(a,b)
    assert hand==pytest.approx(0.) and obj==pytest.approx(30.)
    c=dict(jaw=[0,3**.5/2,.5],axis=[0,0,1])
    hand,obj=decompose(a,c)
    assert hand==pytest.approx(30.) and obj==pytest.approx(0.)

@requires_archive("track139")
def test_reconstruct_baseline():
    from report139 import ROOT,OUT,trajectories,selection,fmt,read
    records=trajectories(ROOT/'joint138',read(OUT/'separation138.json'))
    bad=selection(records,'ground')
    assert len(bad)==21
    assert [fmt(bad,k) for k in ['before_deg','command_deg','contact_deg','contact_mm']]==['4.94','6.14','13.27','14.73']
    assert fmt(selection(records,'ground','expert'),'contact_deg')=='4.83'

def test_clock_does_not_wrap_at_contact():
    c,r,t,p=example()
    c[5,0]=.020
    c[4,0]=.040
    c[3,0]=.060
    dt=approach_labels(c,r,t,p)[0]
    assert int((dt>.04).sum())==3 and dt[1].item()==pytest.approx(.1)
    t[5]=0
    with pytest.raises(AssertionError):approach_labels(c,r,t,p)

@requires_archive("track139")
def test_single_checkpoint(tmp_path):
    from train137 import fingerprint
    from train123 import NativePolicy,np
    from predict123 import Catch
    from accept120 import verify_model
    import subprocess,shutil,ast
    d=Path('results/heavy61_delivery/track139')
    fit=verify_model(d)
    assert fit['tracking_counts']==[48795,27795,21000]
    assert fit['source'] is None and fit['train']==10000 and fit['validation']==500
    assert list(d.glob('*.pt'))==[d/'catch.pt']
    torch.manual_seed(fit['seed'])
    net=NativePolicy().eval()
    assert fingerprint(net)==fit['initial_digest']
    model=Catch(d/'catch.pt')
    weights=model.model.state_dict()
    assert set(weights)==set(net.state_dict()) and not any('probe' in x for x in weights)
    for prefix in ('vision.detector','vision.motion','native.','detail.','robot.','turn.','fuse.','adjust.'):
        assert any(not torch.equal(weights[k],v) for k,v in net.named_parameters() if k.startswith(prefix))
    net.load_state_dict(weights,strict=True)
    for src in (d/'catch.pt',d.parent/'native123/example.npz',Path('scripts/predict123.py')):
        shutil.copyfile(src,tmp_path/src.name)
    with np.load(tmp_path/'example.npz') as z:
        rgb,x,t=[z[k] for k in ('rgb','state','step')]
    with torch.inference_mode():
        expected=net(*map(torch.from_numpy,(rgb,x,t)))[0].numpy()
    action=subprocess.check_output([sys.executable,'-I','predict123.py','catch.pt','example.npz'],cwd=tmp_path)
    np.testing.assert_allclose(ast.literal_eval(action.decode()),expected,rtol=0,atol=3e-5)
    with pytest.raises(ValueError):model(rgb[0,:7],x[0],0)
    with pytest.raises(ValueError):model(rgb[0],np.zeros((8,57)),0)

@requires_archive("track139")
def test_track_acceptance():
    from report139 import ROOT,OUT,trajectories,selection,read,totals,retry_check,sha,np
    from accept120 import verify
    d=ROOT/'track139'
    verify(d)
    checked=read(d/'checked.json')
    audit=trajectories(d,read(OUT/'separation.json'))
    invalid,later,held=retry_check(d,OUT/'retry.json')
    assert 0<=held<=later<=invalid==checked['counts'].get('invalid',0)
    assert checked['active']==len(selection(audit,'all'))
    assert checked['won']==len(selection(audit,'stable'))
    n,caught,active,stable,ground,other=totals(d)
    assert n==256 and caught>=active==stable+ground+other
    assert checked['won']+checked['other_success']==stable
    validation=read(OUT/'validation.json')
    assert validation['weights']==sha(d/'catch.pt')
    a=np.loadtxt(OUT/'V139-xyz.csv',delimiter=',',skiprows=1,encoding='utf8')
    assert a.shape==(2774,9)
    assert set(a[:,0])==set(read(ROOT/'forecast115/plan.json')['validation'])
    np.testing.assert_allclose(np.linalg.norm(a[:,2:5]-a[:,5:8],axis=1),a[:,8])
