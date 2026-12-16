"""Fresh two-term training, isolated deployment and scored physics regression."""
from tests.experiment_inputs import requires_archive
import ast,subprocess,shutil,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train142 import guard,torch,np,fresh,fingerprint,normalize,split_plan
from verify142 import read,verify_metadata,verify_training
from predict123 import Catch

ROOT=Path('results/heavy61_delivery')
MODEL=ROOT/'scratch142'
OUT=Path('output/mt142')

@requires_archive("scratch142")
def test_fresh_pilot():
    pilot=verify_metadata(read(OUT/'pilot.json'),ROOT,True)
    assert (pilot['train'],pilot['validation'])==(88,12)
    plan=split_plan(ROOT,True)
    assert len(plan['validation'])==pilot['validation']
    for key,value in [('source','previous.pt'),('pretraining',{}),('loss_terms',['motion','angle'])]:
        with pytest.raises(AssertionError):verify_metadata({**pilot,key:value},ROOT,True)

def test_refuse_old_weights(tmp_path):
    target=tmp_path/'scratch142'
    check=guard(target)
    for file in ['track139/catch.pt','simple141/catch.pt','scratch142/pilot/catch.pt',
                 'scratch142/other.pth','ckpt.ckpt','pre.safetensors','features.npz']:
        with pytest.raises(RuntimeError):check('open',(str(tmp_path/file),))
    for file in ['catch.pt','catch.tmp.pt']:check('open',(str(target/file),))
    script="import sys;sys.path.insert(0,'scripts');from train142 import *;sys.addaudithook(guard(Path('scratch142')));open('simple141/catch.pt','rb')"
    result=subprocess.run([sys.executable,'-I','-c',script],capture_output=True)
    assert result.returncode and b'External model and features disabled' in result.stderr

def test_statistics_exclude_validation():
    with torch.random.fork_rng(devices=[]):
        a=fresh()
        rgb=torch.randint(256,(20,3,64,64),dtype=torch.uint8)
        x=torch.randn(20,54)
        tick=torch.tensor([0,1,2,0,1,2])
        ix=torch.tensor([0,1,2,10,11,12])[:,None]+torch.arange(8)
        tr=torch.arange(3)
        normalize(a,rgb,x,ix,tick,tr)
        b=fresh()
        x[10:]+=100
        rgb[10:]=0
        normalize(b,rgb,x,ix,tick,tr)
        assert fingerprint(a)==fingerprint(b)
        torch.testing.assert_close(b.obs_mean,x[:10].mean(0))

@requires_archive("scratch142")
def test_deployed_model(tmp_path):
    info=verify_training(MODEL)
    net=fresh().eval()
    before=net.state_dict()
    state=Catch(MODEL/'catch.pt').model.state_dict()
    assert info['initial_digest']==fingerprint(net)
    for name in ['vision.detector','vision.motion','native.','robot.','detail.','turn.','fuse.','adjust.','head.']:
        assert any(not torch.equal(state[k],before[k]) for k in before if k.startswith(name))
    net.load_state_dict(state,strict=True)
    for file in [MODEL/'catch.pt',ROOT/'native123/example.npz',Path('scripts/predict123.py')]:
        shutil.copyfile(file,tmp_path/file.name)
    with np.load(tmp_path/'example.npz') as z:
        rgb,x,t=[z[k] for k in ('rgb','state','step')]
    with torch.inference_mode():
        expected=net(*map(torch.from_numpy,(rgb,x,t)))[0].numpy()
    output=subprocess.check_output([sys.executable,'-I','predict123.py','catch.pt','example.npz'],cwd=tmp_path)
    np.testing.assert_allclose(ast.literal_eval(output.decode()),expected,atol=3e-5,rtol=0)
    model=Catch(tmp_path/'catch.pt')
    with pytest.raises(ValueError):model(rgb[0,:7],x[0],0)
    with pytest.raises(ValueError):model(rgb[0],np.zeros((8,57)),0)

@requires_archive("scratch142")
def test_closed_loop():
    from accept120 import verify
    from report139 import trajectories,selection,totals,retry_check
    verify(MODEL)
    score=read(MODEL/'checked.json')
    records=trajectories(MODEL,read(OUT/'separation.json'))
    assert len(selection(records,'stable'))==score['won']
    assert len(selection(records,'all'))==score['active']
    n,caught,active,won,ground,interrupted=totals(MODEL)
    assert n==256 and caught>=active==won+ground+interrupted
    assert won==score['won']+score['other_success']
    invalid,later,stable=retry_check(MODEL,OUT/'retry.json')
    assert invalid==score['counts'].get('invalid',0)
    assert 0<=stable<=later<=invalid and score['active']+later<=score['eligible']
    from report142 import reviewed
    rows,q=reviewed('scratch142',score)
    assert len(rows)==256 and q['wins']==score['won']+stable
    assert q['extra']==sum(r['held_1s'] and not r['scored'] for r in rows)

def test_first_valid_grasp_cannot_be_replaced():
    from report142 import reconcile
    active=dict(caught=True,active=True,stable=False,ms=40,first_loss_ms=6)
    late=dict(ms=100,active=True,clear=True,gap=1.,free_ms=20,stable=True,loss=None)
    assert reconcile(active,None)==(True,False,40,6)
    with pytest.raises(AssertionError):reconcile(active,late)
    invalid={**active,'active':False}
    assert reconcile(invalid,late)==(True,True,100,None)
    for k,v in [('gap',.99),('free_ms',18),('active',False),('ms',40),('loss',2)]:
        with pytest.raises(AssertionError):reconcile(invalid,{**late,k:v})
