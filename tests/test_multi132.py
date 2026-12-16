"""Regression on V132 labels, time cutoff and one-file deployment."""
from tests.experiment_inputs import requires_archive
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train132 import torch,np,masks,errors,loss_parts,Targets,SOURCE,CACHE
from verify119 import read,sha
from accept120 import verify_model,verify
from predict123 import Catch
from train123 import NativePolicy
ROOT=Path(__file__).resolve().parents[1]/'results/heavy61_delivery'

def test_exact_time_and_hold_excluded():
    ms=torch.tensor([-1,0,2,20,22,40,42,60,62])
    assert masks(ms).sum(1).tolist()==[0,0,1,1,2,2,3,3,4]
    p=torch.full((9,27),.05,requires_grad=True);t=torch.ones_like(p)
    sum(loss_parts(p,t,masks(ms))).backward()
    ok=masks(ms)
    for i,cols in enumerate([list(range(9)),[9,10,11,18,19,20],[12,13,14,21,22,23],[15,16,17,24,25,26]]):
        assert torch.equal(p.grad[:,cols]!=0,ok[:,i:i+1].expand(-1,len(cols)))

def test_axis_sign_and_empty_horizons():
    a=torch.ones((2,27));b=a.clone()
    b[:,3:6]*=-1;b[:,18:]*=-1
    assert sum(loss_parts(a,b,masks(torch.tensor([70,70]))))==0
    assert sum(loss_parts(a,b*2,masks(torch.tensor([0,-20]))))==0

def test_warm_start_cannot_read_validation_labels():
    gen=np.random.default_rng(132);z=gen.normal(size=(160,128))
    y=torch.from_numpy(gen.normal(size=(160,27))).float()
    fit=np.arange(160)<155;head=torch.nn.Linear(128,27)
    t=Targets(y,torch.ones(160,4,dtype=torch.bool),z,fit)
    t.initialize_probe(head);saved=head.weight.detach().clone()
    y[~fit]=1e4;z[~fit]=-10000.
    t.initialize_probe(head)
    assert torch.equal(saved,head.weight)

@requires_archive("multi132")
@pytest.mark.parametrize('name',['multi132','sequence133','lead134','choice135'])
def test_full_deployment(name):
    d=ROOT/name
    info=verify_model(d)
    assert info['source']==SOURCE and info['cache_digest']==CACHE
    assert list(d.glob('*.pt'))==[d/'catch.pt']
    model=Catch(d/'catch.pt')
    weights=model.model.state_dict()
    parent=Catch(ROOT/'branch128/catch.pt').model.state_dict()
    assert weights.keys()==parent.keys() and not any('probe' in key for key in weights)
    for prefix in ('vision.','native.','fuse.blocks.','adjust.'):
        assert any(not torch.equal(parent[k],v) for k,v in weights.items() if k.startswith(prefix))
    for k in ('obs_mean','obs_scale'):assert torch.equal(parent[k],weights[k])
    net=NativePolicy().eval();net.load_state_dict(weights,strict=True)
    with np.load(ROOT/'native123/example.npz') as z:
        rgb,x,t=[torch.from_numpy(z[k]) for k in ('rgb','state','step')]
    with torch.inference_mode():
        result=model(rgb[0].numpy(),x[0].numpy(),int(t[0]))
        np.testing.assert_allclose(result,net(rgb,x,t)[0].numpy(),atol=3e-5,rtol=0)
    with pytest.raises(ValueError):model(rgb[0,:7].numpy(),x[0].numpy(),0)
    verify(d)

@requires_archive("multi132")
@pytest.mark.parametrize('folder,name,labels',[('mt132','multi132',['V128','V132']),('mt133','sequence133',['V132','V133']),('mt134','lead134',['V133','V134']),('mt135','choice135',['V134','V135']),('mt137','scratch137',['V135','V137'])])
def test_frozen_readouts_and_window_filters(folder,name,labels):
    import csv
    out=ROOT.parent.parent/'output'/folder
    score=read(out/'validation.json')
    assert score['weights']==sha(ROOT/name/'catch.pt')
    with (out/'validation.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==5548
    pairs=[(r['id'],r['tick'],r['ms_to_catch']) for r in rows]
    assert pairs[:2774]==pairs[2774:] and len(set(pairs))==2774
    assert {int(r['id']) for r in rows}==set(read(ROOT/'forecast115/plan.json')['validation'])
    for name in labels:
        a=[x for x in rows if x['model']==name]
        for j,key in enumerate('xyz0 xyz20 xyz40 xyz60 axis0 axis20 axis40 axis60 speed radial'.split()):
            assert np.mean([float(x[key]) for x in a])==pytest.approx(score[name]['all']['mean'][j])
        assert [r['n'] for r in score[name]['air']]==[2274,1774,1281]
