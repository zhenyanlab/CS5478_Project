"""Regression: wrong coordinate frames or future leakage cannot pass unnoticed."""
from tests.experiment_inputs import requires_archive
from pathlib import Path
import sys,csv
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit131 import validate
from probe131 import ridge,measure,ROOT,OUT,join

def test_current_frame_not_future_hand():
    series=[]
    for i in range(4):
        series.append((np.array([i*.01,0.,0.]),np.array([i*.09,0.,0.]),np.eye(3),
                       np.array([0.,0.,1.]),np.zeros(3),np.zeros(3),i*.02))
    y=np.zeros((1,28));y[0,[0,3,6]]=[.01,.02,.03];y[0,[11,14,17,23]]=1
    err,_=validate(series,y)
    assert max(err)<1e-8
    y[0,11]=-1
    validate(series,y)
    for k in [0,3,6,11,18,23,24,27]:
        bad=y.copy();bad[0,k]+=.01
        with pytest.raises(AssertionError):validate(series,bad)
    with pytest.raises(AssertionError):validate(series[::-1],y)

def test_validation_targets_not_used_by_probe():
    rng=np.random.default_rng(155)
    x=rng.normal(size=(80,10));y=rng.normal(size=(80,27))
    train=np.arange(80)<60;est=ridge(x,y,train)
    y[~train]+=100
    np.testing.assert_array_equal(est,ridge(x,y,train))
    pred=y.copy();pred[:,12:24]*=-1
    np.testing.assert_allclose(measure(pred,y),0,atol=2e-6)

@requires_archive("audit131")
def test_full_replay_and_features():
    data,plan,err=join(ROOT,OUT)
    assert np.all(err<[1e-6,1e-6,1e-6,1e-5,1e-6,1e-4,1e-6])
    ids=data['meta'][:,0]
    valid=np.isin(ids,plan['validation'])
    assert valid.sum()==2774 and (~valid).sum()==56916
    assert data['robot'].shape==(59690,8,54)
    assert np.isfinite(data['current']).all()
    assert np.max(abs(data['act']))<=1 and (abs(data['act'][:,6])==1).all()

@requires_archive("audit131")
def test_heldout_outputs():
    with (OUT/'probe.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        groups.setdefault(r['method'],[]).append((r['id'],r['tick']))
        for key in ('xyz0','xyz20','xyz40','xyz60','axis0','axis20','axis40','axis60','radial','speed'):
            assert np.isfinite(float(r[key])) and float(r[key])>=0
    assert len(groups)==3 and groups['state']==groups['latent']==groups['combined']
    assert len(set(groups['state']))==2774
    assert len(set(i for i,_ in groups['state']))==500

@requires_archive("audit131")
def test_pixel_alignment_and_exposure_boundaries():
    from report131 import pixels
    from probe131 import read
    cold,windows,starts=pixels()
    assert all(int(r['nearest_offset'])==0 and int(r['max'])<=1 for r in windows)
    assert len({x['id'] for x in windows})==420
    assert len(starts)==420
    with np.load(ROOT/'audit131/features.npz') as z:m=z['meta']
    val=np.isin(m[:,0],read(ROOT/'forecast115/plan.json')['validation'])
    for row in read(OUT/'summary.json')['cutoff']:
        before=m[:,2]>row['ms']
        assert row['fit']==sum(before&~val) and row['n']==sum(before&val)
        assert row['after']+row['exact']+row['fit']==56916
