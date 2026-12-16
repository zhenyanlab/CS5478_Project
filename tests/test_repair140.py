"""Real corrections, exact observation windows and one-weight acceptance."""
from tests.experiment_inputs import requires_archive
import sys,io,zipfile,json,hashlib,ast,subprocess,shutil
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train140 import indices,torch,np,NativePolicy,SOURCE
from verify140 import read,sha,verify_training
from predict123 import Catch
from accept120 import verify

ROOT=Path('results/heavy61_delivery')
DATA=ROOT/'recover140_data'
OUT=Path('output/mt140')
MODEL=ROOT/'repair140'

def test_exclude_failed_actions_keep_history():
    ix,tick,phase=indices(7,3)
    assert tick[0]==3 and tick[-1]==16
    assert np.array_equal(ix[0],np.arange(3,11))
    assert np.array_equal(ix[:,-1],tick+7)
    assert (phase<0).sum()==4
    for bad in (-1,7,8):
        with pytest.raises(ValueError):indices(7,bad)

@requires_archive("recover140_data")
def test_audited_inputs():
    from check140 import verify_tables
    attempts={r['id']:r for r in read(OUT/'attempts-500.json')}
    count=0;prefix=0
    with zipfile.ZipFile(DATA/'cache-500.zip') as z:
        manifest=json.loads(z.read('manifest.json'))
        for row in manifest:
            i=row['id'];prior=attempts[i]
            assert prior['accepted'] and not prior['reference']['stable']
            assert not prior['reference']['caught'] or prior['reference']['ground']
            clip=DATA/'clips'/f'{i}.zip';raw=DATA/'raw'/f'{i}.npz'
            assert sha(clip)==row['zip'] and sha(raw)==prior['raw_sha']
            buf=z.read(f'{i}.npz')
            assert hashlib.sha256(buf).hexdigest()==row['cache']
            with np.load(raw) as d,np.load(io.BytesIO(buf)) as f,zipfile.ZipFile(clip) as v:
                assert len(v.namelist())==3 and v.testzip() is None
                blobs=[v.read(f'fresh/{i}'+suffix) for suffix in ['.mp4','-frames.csv','-commands.csv']]
                assert hashlib.sha256(blobs[0]).hexdigest()==row['video']
                np.testing.assert_array_equal(verify_tables(d,blobs),f['u'])
                n=int(f['n']);j=int(f['begin']);prefix+=j
                np.testing.assert_array_equal(f['u'][:j],prior['commands'][:j])
                np.testing.assert_array_equal(f['u'][j],prior['first_correction'])
                assert str(f['state'])==row['state']==prior['state']
                assert (f['contact'][:,0]>0).sum()==min(n,3)
                ix,tick,phase=indices(n,j)
                assert tick.min()==j and ix.max()==len(f['obs'])-1
                np.testing.assert_array_equal(f['obs'][:j+8],d['prefix_state'])
                np.testing.assert_array_equal(f['low'][:j+8],d['prefix_low'])
                np.testing.assert_array_equal(f['tile'][:j+8],d['prefix_tile'])
                np.testing.assert_array_equal(f['obs'][8:,27:34],f['u'][:-1])
                c=d['outcome_contacts']
                assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
                count+=len(tick)
    assert (len(manifest),prefix,count)==(139,309,1908)

@requires_archive("recover140_data")
def test_deployment_isolated(tmp_path):
    info=verify_training(MODEL)
    assert list(MODEL.glob('*.pt'))==[MODEL/'catch.pt']
    assert info['source']==SOURCE
    net=NativePolicy().eval()
    sd=Catch(MODEL/'catch.pt').model.state_dict()
    assert set(sd)==set(net.state_dict()) and not any('probe' in n for n in sd)
    before=Catch(ROOT/'track139/catch.pt').model.state_dict()
    assert set(before)==set(sd)
    for k in ['obs_scale','obs_mean','mean','std']:
        assert torch.equal(before[k],sd[k])
    for prefix in ['vision.detector','vision.motion','native.','robot.','detail.','turn.','fuse.','adjust.']:
        assert any(not torch.equal(sd[k],before[k]) for k in sd if k.startswith(prefix))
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

@requires_archive("recover140_data")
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
    training={r['state'] for r in read(OUT/'attempts-500.json')}
    assert not training.intersection(r['state_sha'] for r in read(MODEL/'results.json')['rows'])
