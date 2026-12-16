from tests.experiment_inputs import requires_archive
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train138 import JointTargets,accumulate,action_term,normalized,torch,projected,geometry

def example():
    c=torch.zeros(5,13)
    c[:,0]=torch.tensor([.050,.030,.010,0,.020])
    c[:,6]=1.
    c[:,8]=1.
    rot=torch.eye(3).repeat(5,1,1)
    mat=torch.eye(6)*.02
    return c,rot,mat

def test_partial_command_and_boundary():
    c,r,m=example()
    u=torch.ones(5,6)
    u[3:]=100
    x,y=accumulate(u,m,r,c)
    torch.testing.assert_close(x[:,0],torch.tensor([.05,.03,.01,0.,2.]))
    torch.testing.assert_close(y,x)
    r[1]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    torch.testing.assert_close(accumulate(u,m,r,c)[0][0],torch.tensor([.01,.05,.05]))

def test_policy_gradient_and_mask():
    c,r,m=example()
    delta=torch.full((5,6),.3,requires_grad=True)
    loss=action_term(delta,m,r,c)
    loss.backward()
    assert loss>0 and torch.isfinite(delta.grad).all()
    assert (delta.grad[:3,:3].norm(dim=1)>0).all() and (delta.grad[:3,3:].norm(dim=1)>0).all()
    assert delta.grad[3].abs().sum()==0
    assert action_term(delta*0,m,r,c)==0
    assert action_term(delta,m,r,c*0)==0

def test_axis_equivalence():
    c,r,m=example()
    c[:,1:4]=torch.tensor([.003,.004,.008])
    a=normalized(c)
    torch.testing.assert_close(a[0],torch.tensor([1.25,.3,.4,0.,0.,0.,0.,0.]))
    c[:,4:7]*=-1
    torch.testing.assert_close(a,normalized(c))
    for x,y in zip(projected(torch.zeros(5,6),m,r,c),geometry(c)):
        torch.testing.assert_close(x,y)

def test_jaw_gradient_and_mask():
    obj=object.__new__(JointTargets)
    obj.c=example()[0]
    obj.pref=-torch.ones(5)
    obj.open_weight=.15
    obj.u=torch.ones(5,7)
    obj.u[0,-1]=-1
    jaw=torch.zeros(5,requires_grad=True)
    obj.decision_loss(torch.arange(5),jaw).backward()
    assert jaw.grad[0]>0 and jaw.grad[1]<0 and jaw.grad[3]==0

@requires_archive("joint138")
def test_one_weight_deployment_and_closure(tmp_path):
    from accept120 import verify_model,verify
    from predict123 import Catch
    from train123 import NativePolicy,np
    from train137 import fingerprint
    import shutil,ast,subprocess,pytest
    project=Path(__file__).resolve().parents[1]
    root=project/'results/heavy61_delivery'
    d=root/'joint138'
    info=verify_model(d)
    assert list(d.glob('*.pt'))==[d/'catch.pt']
    torch.manual_seed(info['seed'])
    net=NativePolicy().eval()
    assert fingerprint(net)==info['initial_digest']
    model=Catch(d/'catch.pt')
    sd=model.model.state_dict()
    assert set(sd)==set(net.state_dict()) and not any('probe' in n for n in sd)
    for name in ['vision.detector','vision.motion','turn.','robot.','native.','detail.','fuse.','adjust.']:
        assert any(not torch.equal(p,sd[k]) for k,p in net.named_parameters() if k.startswith(name))
    net.load_state_dict(sd,strict=True)
    with np.load(root/'native123/example.npz',allow_pickle=False) as example:
        rgb,state,tick=[example[k] for k in ('rgb','state','step')]
    with torch.inference_mode():
        expected=net(*map(torch.from_numpy,(rgb,state,tick)))[0].numpy()
    for src in (d/'catch.pt',root/'native123/example.npz',project/'scripts/predict123.py'):
        shutil.copyfile(src,tmp_path/src.name)
    independent=subprocess.check_output([sys.executable,'-I','predict123.py','catch.pt','example.npz'],cwd=tmp_path)
    np.testing.assert_allclose(ast.literal_eval(independent.decode()),expected,rtol=0,atol=3e-5)
    with pytest.raises(ValueError):model(rgb[0,:7],state[0],0)
    with pytest.raises(ValueError):model(rgb[0],np.zeros((8,57)),0)
    verify(d)

@requires_archive("joint138")
def test_held_out_metrics_and_drift():
    from report138 import ROOT,OUT,read,metrics,totals,fmt,NAMES,np
    q=read(OUT/'validation.json')
    assert q['weights']==read(ROOT/'joint138/fit.json')['weights']
    for folder,name in NAMES.items():
        g=metrics(ROOT/folder)
        n,caught,active,won,ground,lost=totals(ROOT/folder)
        assert n==256 and n>=caught>=active and won+ground+lost==active
        score=read(ROOT/folder/'checked.json')
        assert len(g['active'])==score['active'] and len(g['stable'])==score['won']
        assert won==score['won']+score['other_success']
        a=np.loadtxt(OUT/f'{name}-xyz.csv',delimiter=',',skiprows=1,encoding='utf8')
        assert len(a)==2774 and set(a[:,0])==set(read(ROOT/'forecast115/plan.json')['validation'])
        np.testing.assert_allclose(np.linalg.norm(a[:,2:5]-a[:,5:8],axis=1),a[:,8])
    assert fmt(metrics(ROOT/'scratch137')['ground'],'contact_mm')=='18.39'
    retry=read(OUT/'retry.json')
    raw=read(ROOT/'joint138/results.json')
    assert [r['index'] for r in retry]==[r['index'] for r in raw['rows'] if r['eligible'] and r['model']['caught'] and not r['model']['active']]
    for r in retry:
        h=r['found']
        if h:
            assert h['free_ms']>=20 and h['gap']>=1 and h['active'] and h['ms']>r['first_ms']
            assert h['stable']==(h['loss'] is None)

def test_gap_and_duration_must_belong_to_one_interval():
    from audit138 import free_intervals,np
    rows=np.zeros((16,4))
    rows[10,0]=1
    rows[15,0]=1
    gaps=[.6]*10+[0]+[2]*4+[0]
    assert free_intervals(rows,gaps)==[(0,20,.6),(22,8,2.)]
    assert not any(dt>=20 and g>=1 for _,dt,g in free_intervals(rows,gaps))
    gaps[7]=1.
    assert any(dt>=20 and g>=1 for _,dt,g in free_intervals(rows,gaps))
