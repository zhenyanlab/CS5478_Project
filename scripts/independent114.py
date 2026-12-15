"""Reproduce independent wins by physics replay of recorded actions only."""
import sys,csv
from pathlib import Path
from diagnose112 import np,mp,st,transport,geometry,replay,read,hashlib

def verify(out):
    st.init(mp.Lock())
    d=read(out/'results.json')
    rows=[['试验编号','脱手到夹住_ms','完全脱离_ms','最大间隙_mm','夹住后_ms','机器人接触数','地面接触数','球接触数','双指受力']]
    for r in d['rows']:
        if r['eligible'] or not r['model']['stable']:continue
        i=r['index'];t=r['release'];m=r['model']
        snaps,arr,meta=transport(r['seed'],range(t-30,t))
        b=snaps[t][0]
        assert meta['release']==t and hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest()==r['state_sha']
        prior={k:geometry(snaps[t+k//2][0]) for k in range(-60,0,2)}
        with np.load(out/'eval'/d['run']/f'{i}.npz') as z:
            np.testing.assert_array_equal(z['contacts'],arr['contacts'])
            result=replay(b,z,'model',m,prior,z['contacts'],t)
            assert result['stable_contact'] and not result['fail'] and len(z['model_hold'])==501
            for j,c in enumerate(z['model_hold']):
                rows.append([i,m['ms'],m['free_ms'],m['gap_mm'],2*j,*map(int,c)])
            print('replayed',i,m['ms'],result['close'],len(z['model_hold']))
    assert len(rows)==1+501*d['summary']['other_success']
    with (out/'independent.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
if __name__=='__main__':verify(Path(sys.argv[1]))
