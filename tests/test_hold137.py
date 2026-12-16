"""Strict hold diagnostics: all substeps, intervention isolation and tripwire cases."""
from tests.experiment_inputs import requires_archive, requires_panda
from pathlib import Path
import sys,json,csv
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hold137 import ROOT,OUT,MODES,outcome,case,st,mp,np,digest,FN_PAD_MIN

def test_endpoint_inclusive_and_transient():
    t=np.zeros((501,7));t[:,3]=1
    assert outcome(t)['stable']
    t[-1,3]=0
    assert outcome(t)['loss_ms']==1000
    t[-1,3]=1;t[1,3]=0
    assert outcome(t)['loss_ms']==2 and outcome(t)['end_grip']
    with pytest.raises(AssertionError):outcome(t[:-1])

@requires_archive("scratch137")
def test_archived_signals_and_counterfactuals():
    data=json.loads((OUT/'data.json').read_bytes())
    raw=json.loads((ROOT/'results.json').read_bytes())
    assert digest(ROOT/'results.json')==data['source'] and FN_PAD_MIN==data['threshold']==.05
    with np.load(OUT/'signals.npz') as z:
        t=z['traces'];u=z['actions'];ids=z['ids'];assert z['modes'].tolist()==list(MODES)
    eligible=[x for x in raw['rows'] if x['eligible'] and x['model']['active']]
    assert len(eligible)==len(data['cases'])==60 and t.shape==(60,4,501,7) and u.shape==(60,4,50,7)
    assert np.isfinite(u).all() and np.max(abs(u))<=1
    np.testing.assert_array_equal(t[:,:,:,3],(t[:,:,:,4:6]>=FN_PAD_MIN).all(-1))
    for i,(original,r) in enumerate(zip(eligible,data['cases'],strict=True)):
        assert ids[i]==r['index']==original['index']
        with np.load(ROOT/'eval'/raw['run']/f"{r['index']}.npz") as ref:
            np.testing.assert_array_equal(t[i,0,:,:4],ref['model_hold'])
            np.testing.assert_array_equal(u[i,0],np.vstack([ref['model_extra'],ref['model_fixed']]))
        assert original['model']['wait']==r['next_ms']
        for j,name in enumerate(MODES):
            k=1+r['next_ms']//2
            np.testing.assert_array_equal(t[i,j,:k],t[i,0,:k])
            assert r[name]==outcome(t[i,j])
    np.testing.assert_array_equal(u[:,0,:10,:6],u[:,1,:10,:6])
    np.testing.assert_array_equal(u[:,0,:10,6],u[:,2,:10,6])
    assert np.all(u[:,[1,3],:10,6]==1)
    assert ((t[:,:,:,3]>0)&(t[:,:,:,1]==0)).all(2).sum(0).tolist()==[23,23,19,19]
    assert np.any(t[:,:,:,1],axis=2).sum(0).tolist()==[23,22,25,24]
    missed=[r for r in data['cases'] if not r['original']['stable']]
    assert sum(r['original']['loss_ms']<=r['next_ms'] for r in missed)==10
    assert sum(r['original']['end_grip'] and not r['original']['ground'] and not r['original']['detached'] for r in missed)==14
    assert sum(r['open_ms'] is not None and r['open_ms']>r['original']['loss_ms'] for r in missed)==9
    assert all(r['original']['loss_ms']==r['lock']['loss_ms'] for r in missed)
    with (OUT/'cases.csv').open(encoding='utf-8-sig') as f:rows=list(csv.reader(f))[1:]
    assert len(rows)==240 and [sum(r[5]=='True' for r in rows[k::4]) for k in range(4)]==[23,23,19,19]

@requires_archive("scratch137")
@requires_panda
def test_real_mujoco_examples():
    st.init(mp.Lock())
    raw=json.loads((ROOT/'results.json').read_bytes())
    with np.load(OUT/'signals.npz') as z:
        ids=z['ids'].tolist();t=z['traces'];u=z['actions']
    for i in (11,50,238):
        r,s,a=case((ROOT/'eval'/raw['run'],raw['rows'][i]))
        assert r['index']==i
        np.testing.assert_array_equal(t[ids.index(i)],s)
        np.testing.assert_array_equal(u[ids.index(i)],a)
