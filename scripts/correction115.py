"""Replay the random audit samples with and without recorded post-contact corrections."""
import sys,time,zipfile,json
from pathlib import Path
from generate115 import g,np,grasp_outcome
from merge109 import table,encode
def verify(out,i):
    with np.load(out/'raw'/f'{i}.npz') as z:d=dict(z)
    t=int(d['t']);n=len(d['cmd'])
    start=i-(i-1)%25
    with zipfile.ZipFile(out/'chunks'/f'{start}.zip') as z:
        assert json.loads(z.read('records.json'))['checked']==i
        a=np.array([r[4:] for r in table(z.read(f'fresh/{109000000+i}-commands.csv'))[1:]],float)
    warm=len(d['warm']);j=warm+(t+9)//10
    b,q,pre=g.prefix(d['x'],d['R'],a[:warm],a[warm:j],json.loads(str(d['spec'])),t)
    np.testing.assert_array_equal(q,d['hist']);np.testing.assert_array_equal(pre,d['pre'])
    u=a[j:j+n];correction=a[j+n:j+n+int(d['correction_steps'])]
    def replay(extra):
        return grasp_outcome.record_outcome(g.fork(b),u,d['post'],g.fast_contact,settling=extra)
    corrected=replay(correction)
    for k in ['outcome_contacts','outcome_actions','outcome_qpos']:
        np.testing.assert_array_equal(corrected[k],d[k])
    c=corrected['outcome_contacts']
    assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
    orig=replay(None)['outcome_contacts'] if len(correction) else c
    lost=np.flatnonzero((orig[:,3]==0)|(orig[:,1]>0))
    return [109000000+i,len(correction),int(len(lost)>0),int(2*lost[0]) if len(lost) else '']
def run(out,first,cap):
    g.st.init(g.mp.Lock());rows=[]
    jobs=g.read(out/f'checks_{first}.json')
    for k,n,i in jobs[:cap]:
        if not (out/'prepared'/f'{k}.npz').is_file():raise RuntimeError(k)
        rows.append(verify(out,i))
    (out/f'correction-{first}-{cap}.csv').write_bytes(encode([['编号','修正步数','去掉修正后失稳','首次失稳毫秒'],*rows]))
    print(len(rows),sum(r[1]>0 for r in rows),sum(r[2] for r in rows),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
