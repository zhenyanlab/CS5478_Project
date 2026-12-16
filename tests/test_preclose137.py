"""Diagnostic-only preclose intervention regression tests on archived physics."""
from tests.experiment_inputs import requires_archive, requires_panda
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from preclose137 import case,KEYS,read,OUT,ROOT,mp,st,np,digest,perturb
from compare_preclose137 import ranking

def test_rank_ties_and_same_time():
    x=np.array([[1,1,2],[2,1,1],[3,1,0],[4,1,-1]])
    r=ranking(x,np.array([False,False,True,True]),np.array([1,2,1,2]))
    assert r['pairs']==2 and r['auc']==r['matched']==[1,.5,0]

def test_command_bounds():
    a=np.array([.9,-.7,.05,.35,.1,.1,-1],dtype=np.float32)
    for k in range(3):
        b=perturb(a,k,np.array([.5,-.5,-.8]))
        assert b[6]==a[6] and abs(b).max()<=1 and np.linalg.norm(b[3:6])<=.550001
        if k<2:np.testing.assert_array_equal(b[3:],a[3:])
        else:np.testing.assert_array_equal(b[:3],a[:3])

@requires_archive("scratch137")
def test_full_archive_and_changes():
    d=read(OUT/'branches.json')
    raw=read(ROOT/'results.json')
    assert d['source']==digest(ROOT/'results.json')
    original=read(OUT.parent/'hold/data.json')['cases']
    assert [c['index'] for c in d['cases']]==[c['index'] for c in original]
    assert len(original)==60
    for r,old in zip(d['cases'],original):
        ref=r['variants']['original']
        assert ref['loss']==old['original']['loss_ms']
        assert ref['category']==('stable' if old['original']['stable'] else 'ground' if old['original']['ground'] else 'interrupted')
        with np.load(ROOT/'eval'/raw['run']/f"{r['index']}.npz") as z:u=z['model_actions']
        i=r['tick']
        assert (i+1)*20==r['close_ms'] and u[i,6]<0<u[i+1,6]
        np.testing.assert_array_equal(ref['command'],u[i])
        for kind in ('wide','variants'):
            for k,key in enumerate(KEYS):
                item=r[kind][key]
                assert item['measured'][k]<=ref['measured'][k]+1.e-9
                cmd=np.atleast_2d(item['command'])
                assert len(cmd)==(min(3,i+1) if kind=='wide' else 1)
                src=u[i+1-len(cmd):i+1]
                np.testing.assert_array_equal(cmd[:,6],src[:,6])
                if k<2:np.testing.assert_array_equal(cmd[:,3:],src[:,3:])
                else:np.testing.assert_array_equal(cmd[:,:3],src[:,:3])
    with (OUT/'observations.csv').open(encoding='utf-8-sig') as f:rows=list(csv.reader(f))[1:]
    assert len(rows)==29+35+3*60 and min(int(x[4]) for x in rows)==0
    with (OUT/'changes.csv').open(encoding='utf-8-sig') as f:changes=list(csv.reader(f))[1:]
    assert len(changes)==360
    assert [row['stable'] for row in read(OUT/'summary.json')['branches']]==[22,21,22,20,18,20]

@requires_archive("scratch137")
@requires_panda
def test_three_actual_mujoco_replays():
    data=read(ROOT/'results.json')
    audit={x['index']:x['model'] for x in read(ROOT/'audit/replay.json')['rows']}
    cases=read(OUT/'branches.json')['cases']
    st.init(mp.Lock())
    for category in ('stable','interrupted','ground'):
        expected=next(x for x in cases if x['variants']['original']['category']==category)
        i=expected['index']
        assert case((ROOT/'eval'/data['run'],data['rows'][i],audit[i]))==expected
