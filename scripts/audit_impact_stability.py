"""Recompute outcomes from 2 ms traces, including paired no-impact controls."""
import json,sys
from pathlib import Path
import numpy as np

def audit(p):
    read=lambda f:json.loads((p/f).read_text())
    cases=read('manifest.json')['cases']
    data={s:{r['id']:r for r in read(s+'.json')} for s in ('hold','impact')}
    assert all(set(d)==set(range(len(cases))) for d in data.values())
    result={}
    for it in ('1','20'):
        stable=[];eligible=[];drops=[];miss=[];drifts=[];ground=[];unready=[];unstable=[];final_grip=[]
        for c in cases:
            i=c['id'];folder=p/f'{i:03}'
            assert data['hold'][i]['ready']==data['impact'][i]['ready']
            if not data['hold'][i]['ready']:unready.append(i);continue
            for phase in ('hold','impact'):
                a=np.load(folder/f'{phase}_{it}.npz')['trace']
                assert np.isfinite(a).all() and len(a)<=6000
                r=data[phase][i][it]
                assert r['ground']==bool(a[:,1].any()) and r['hit']==bool(a[:,2].any())
                assert r['held']==bool(len(a)==6000 and a[:,3].all() and not r['ground'])
                free=np.flatnonzero(np.convolve(((a[:,0]+a[:,1])==0).astype(int),np.ones(10),'valid')==10)
                assert r['detached']==bool(len(free))
                if phase=='hold':
                    assert not r['hit']
                    if r['held']:
                        stable.append(i);drifts.append(float(np.linalg.norm(a[-1,4:]-a[0,4:])*1000))
                    else:unstable.append(i)
                elif not r['hit']:miss.append(i)
                elif i in stable:
                    eligible.append(i)
                    if not r['ground'] and a[-50:,3].all():final_grip.append(i)
                    if len(free) and free[0]>np.argmax(a[:,2]):drops.append(i)
                    if r['ground']:ground.append(i)
        result[it]=dict(total=len(cases),unready=unready,stable=len(stable),unstable=unstable,
            median_stable_drift_mm=float(np.median(drifts)) if drifts else None,miss=miss,
            stable_and_hit=len(eligible),detached_after_hit=drops,ground_after_hit=ground,
            bilateral_last_100ms=len(final_grip))
    (p/'audit.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':print(audit(Path(sys.argv[1])))
