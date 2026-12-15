"""Unit, recorded robot, deployment, and fresh closed-loop checks for the aligned policy."""
import ast,subprocess,sys,shutil
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from train118 import Aligned,offset,terms,torch,np,read,digest
from prepare115 import g,table
from targets113 import geometry
from fresh108 import summarize
from predict114 import Catch
out=ROOT/'results/heavy61_delivery/alignment118'
src=out.parent/'forecast115'

@pytest.mark.skipif(not (src/'raw/115001.npz').exists(),reason='Requires external training archives')
def test_true_cylinder_distance():
    with np.load(src/'prepared/115001.npz') as z,np.load(src/'raw/115001.npz') as raw:
        n=len(raw['cmd'])
        obs=z['obs'][7:n+7];y=z['y'][:n]
        target=offset(obs,y,np.arange(n))
        assert not target[0].any()
        b=g.restore(raw['x'],raw['R'])
        for i in range(1,n):
            b.data.qpos[:]=raw['chase'][i]
            o,a,h,v=geometry(b)
            err=o-h
            expected=np.linalg.norm(err-a*(a@err))
            assert abs(np.linalg.norm(target[i])-expected)<1e-6
        broken=obs.copy();broken[1,48]+=.01
        with pytest.raises(AssertionError):offset(broken,y,np.arange(n))

def test_edge_priority_and_masking():
    a=torch.zeros(3,6,requires_grad=True);j=torch.zeros(3,requires_grad=True)
    r=torch.zeros(3,3,requires_grad=True);cmd=torch.ones(3,7);goal=torch.ones(3,3)*.01
    w=torch.ones(3);edge=torch.tensor([False,True,False]);mask=torch.tensor([False,True,False])
    m,t,p=terms(a,j,r,cmd,goal,w,edge,mask)
    (m+t+.25*p).backward()
    torch.testing.assert_close(j.grad[1],j.grad[0]*1.4)
    assert not r.grad[[0,2]].count_nonzero() and r.grad[1].abs().min()>0
    assert a.grad.abs().min()>0

@pytest.mark.skipif(not (out/'catch.pt').exists(),reason='Archived V118 checkpoint not installed')
def test_loaded_policy_uses_all_channels(tmp_path):
    check_loaded_policy(tmp_path,out,Aligned)

def check_loaded_policy(tmp_path,out,model_type,source_digest=None):
    info=read(out/'fit.json')
    assert info['source']==(source_digest or digest(src/'catch.pt')) and info['weights']==digest(out/'catch.pt')
    assert info['plan']==digest(src/'plan.json') and not info['pilot']
    assert info['train']==10000 and info['validation']==500
    assert min(info['grad'].values())>0 and info['best']==min(info['history'][1:],key=lambda x:x['action'])['epoch']
    example=out/'example.npz' if source_digest else src/'example.npz'
    for p in [example,out/'catch.pt']:shutil.copyfile(p,tmp_path/p.name)
    cmd=[sys.executable,'-I',str(ROOT/'scripts/predict114.py'),'catch.pt','example.npz']
    action=ast.literal_eval(subprocess.check_output(cmd,cwd=tmp_path).decode())
    policy=Catch(tmp_path/'catch.pt')
    assert set(policy.model.state_dict())==set(model_type().state_dict())
    with np.load(tmp_path/'example.npz') as z:
        im=z['rgb'][0];x=z['state'][0]
        np.testing.assert_allclose(action,policy(im,x,0),atol=1e-5)
        with pytest.raises(ValueError):policy(im,x[:,:16],0)
        with pytest.raises(ValueError):policy(im[:7],x,0)
        with pytest.raises(ValueError):policy(im,x*np.nan,0)
    # Differentiate exported actions on the same real eight-frame RGB sequence.
    sample=torch.from_numpy(im)[None]
    state=torch.from_numpy(x)[None].clone().requires_grad_()
    result=policy.model(sample,state,torch.tensor([0]))
    grad=torch.autograd.grad(result[:,:6].sum(),state)[0].abs().amax(dim=0)
    assert torch.isfinite(grad).all() and (grad.amax(0)>0).all() and (grad.amax(1)>0).all()
    assert result.shape==(1,7) and torch.all(result[:,6].abs()==1)
    assert info['masked']['extra']['action']!=info['history'][info['best']]['action']
    assert info['masked']['detail']['action']!=info['history'][info['best']]['action']

@pytest.mark.skipif(not (out/'results.json').exists(),reason='Archived V118 trials not installed')
def test_closed_loop():
    check_closed_loop(out)

def check_closed_loop(out,additional=()):
    d=read(out/'results.json')
    assert d['model']==digest(out/'catch.pt') and d['summary']==summarize(d['rows'])
    states={r[23] for r in table((src/'index.csv').read_bytes())[1:]}
    states.update(r[23] for r in table((src.parent/'stable109/caught-20037-index.csv').read_bytes())[1:])
    seeds=set()
    for name in ['fresh108','round110','round111','lead113','wrist114','forecast115','inference116',*additional]:
        for row in read(src.parent/name/'results.json')['rows']:
            states.add(row['state_sha']);seeds.add(row['seed'])
    assert len(d['rows'])==512==len({tuple(r['hit']['joints']) for r in d['rows']})
    for i,r in enumerate(d['rows']):
        assert r['index']==i and r['state_sha'] not in states and r['seed'] not in seeds
        states.add(r['state_sha']);seeds.add(r['seed'])
        assert r['strike']['ball_mass_kg']==.08 and r['hit']['tick']<r['release']
        with np.load(out/'eval'/d['run']/f'{i}.npz') as z:
            assert z['contacts'][r['hit']['tick']-1,2]>0 and (z['pre'][:,6]>.999).all() and (z['approach'][:,6]>.999).all()
            m=r['model'];a=z['model_actions']
            assert a.shape[1]==7 and np.isfinite(a).all() and 0<np.linalg.norm(a[:,3:6],axis=1).max()<=.550001
            np.testing.assert_allclose(z['model_times'],.02*np.arange(len(a)+m['extra']),atol=1e-8)
            assert ('expert_hold' in z)==r['eligible']
            if r['eligible']:
                c=z['expert_hold'];assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
            if m['caught']:
                c=z['model_hold']
                assert m['extra']==10 and c.shape==(501,4) and m['stable']==bool(m['active'] and c[:,3].all() and not c[:,1].any())
                if m['active']:assert m['free_ms']>=20 and m['gap_mm']>=1
            else:assert not m['stable'] and m['extra']==0
    audit=read(out/'audit/replay.json')
    assert audit['source']==digest(out/'results.json')
    assert [r['index'] for r in audit['rows']]==[r['index'] for r in d['rows'] if r['eligible']]
    assert all(r['expert']['stable_contact'] for r in audit['rows'])
    assert len(table((out/'independent.csv').read_bytes()))==1+501*d['summary']['other_success']
