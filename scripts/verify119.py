"""Offline acceptance of the frozen release and dataset. No other checkpoint required."""
import sys,hashlib,subprocess,ast,json,csv,io
from pathlib import Path
import numpy as np

SHA='263af78ba685bff92f9f5400e3c275e38416027aacfb1131f2d4f8515b0b1501'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return list(csv.reader(io.StringIO(p.read_text(encoding='utf-8-sig'))))[1:]

def data(out,local):
    src=out.parent/'forecast115';plan=read(src/'plan.json')
    assert read(out/'fit.json')['plan']==sha(src/'plan.json') and len(plan['batches'])==420
    ids=set()
    for k,d,h in plan['batches']:
        folder=('prepared' if d=='local' else 'remote') if local else d
        file=src/folder/f'{k}.npz'
        assert sha(file)==h,file
        with np.load(file) as a:
            batch=a['audit'][:,0].astype(int)
            assert len(batch)==25 and len(set(batch))==25 and ids.isdisjoint(batch)
            ids.update(batch)
    assert len(ids)==10500 and len(set(plan['validation']))==500 and set(plan['validation'])<=ids
    print('verified 420 feature shards, 10000 train + 500 validation',flush=True)
    if not local:return
    assert sha(src/'shards.csv')==plan['shards'] and sha(src/'index.csv')==plan['index']
    manifest=rows(src/'shards.csv')
    assert len(manifest)==420
    for k,rel,h,_,_ in manifest:assert sha(src.parent/rel)==h,rel
    print('verified 420 original video/control shards',flush=True)
    for sums in [src/'CS5478-115-train10000-val500.sha256',src/'parts-1GB/SHA256SUMS.txt']:
        for line in sums.read_text(encoding='utf-8-sig').splitlines():
            h,name=line.split()
            assert sha(sums.parent/name)==h
    print('verified complete dataset archive + all parts',flush=True)

def standalone(out):
    fit=read(out/'fit.json')
    assert fit['weights']==sha(out/'catch.pt')==SHA
    assert fit['train']==10000 and fit['validation']==500 and fit['best']==8
    pred=Path(__file__).with_name('predict114.py')
    action=ast.literal_eval(subprocess.check_output([sys.executable,'-I',str(pred),str(out/'catch.pt'),
              str(out/'example.npz')]).decode())
    assert len(action)==7 and np.isfinite(action).all() and abs(action[6])==1
    np.testing.assert_allclose(action,[-.99953675,-.93108612,.28748685,-.26109964,-.00184127,.04998055,-1],atol=2e-5)
    print('single file inference',SHA,action,flush=True)

def closed(out):
    from render_continuous119 import validate
    from fresh108 import summarize
    r=read(out/'results.json');audit=read(out/'audit/replay.json')
    assert r['model']==SHA and r['summary']==summarize(r['rows']) and len(r['rows'])==512
    assert audit['source']==sha(out/'results.json')
    assert [x['index'] for x in audit['rows']]==[x['index'] for x in r['rows'] if x['eligible']]
    assert all(x['expert']['stable_contact'] for x in audit['rows'])
    assert len(rows(out/'independent.csv'))==4*501
    assert (r['summary']['eligible'],r['summary']['won'],r['summary']['other_success'])==(205,63,4)
    exclusion=read(out/'exclusion.json')
    states=set(exclusion['states']);seeds=set(exclusion['seeds'])
    for i,v in enumerate(r['rows']):
        assert v['index']==i and v['seed'] not in seeds and v['state_sha'] not in states
        assert v['strike']['ball_mass_kg']==.08 and v['hit']['tick']<v['release']
        with np.load(out/'eval'/r['run']/f'{i}.npz') as z:
            m=v['model'];a=z['model_actions']
            np.testing.assert_allclose(z['model_times'],.02*np.arange(len(a)+m['extra']),atol=1e-8)
            assert z['contacts'][v['hit']['tick']-1,2]>0 and (z['pre'][:,6]>.999).all() and (z['approach'][:,6]>.999).all()
            assert a.shape[1]==7 and np.isfinite(a).all() and 0<np.linalg.norm(a[:,3:6],axis=1).max()<=.550001
            assert ('expert_hold' in z)==v['eligible']
            if v['eligible']:
                c=z['expert_hold'];assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
            if m['caught']:
                c=z['model_hold']
                assert m['extra']==10 and c.shape==(501,4) and m['stable']==bool(m['active'] and c[:,3].all() and not c[:,1].any())
                if m['active']:assert m['free_ms']>=20 and m['gap_mm']>=1
            else:assert not m['stable'] and m['extra']==0
    movie=out/'continuous'
    ev,ts,q=validate(movie)
    assert len(ev)==4 and [x['pickup'] for x in ev]==[False,False,True,True]
    for m in read(movie/'movies.json'):
        assert sha(movie/m['file'])==m['sha'] and m['frames']==round(m['seconds']*50)
    print('verified',r['summary'],'and 4 continuous impacts',flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve();local='--remote' not in sys.argv
    standalone(out)
    if local:closed(out)
    if '--full' in sys.argv:data(out,local)
