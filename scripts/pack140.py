"""Pack the audited training-only replacements. Original packages remain unmodified."""
from collect140 import OUT,LOG,ROOT,read,sha,np,g,select,zipfile,io,json,sys
from label124 import init,frame
import multiprocessing as mp

def contact(d):
    n=len(d['cmd']);ms=int(d['outcome_ms'][0])
    assert ms==2*len(d['post'])
    assert d['outcome_contacts'].shape==(501,4) and d['outcome_contacts'][:,3].all() and not d['outcome_contacts'][:,1].any()
    result=np.zeros((n+10,13),np.float32)
    h,R,o,a=frame(d['outcome_qpos'][0])
    for i in range(max(n-3,0),n):
        p,B,x,b=frame(d['chase'][i])
        dt=(ms-20*i)*.001
        result[i]=np.r_[dt,B.T@(o-h),B.T@a,B.T@R[:,1],B.T@((o-h)-(x-p))/dt]
    return result

def pack(limit):
    from hashlib import sha256
    init(mp.Lock())
    rows=read(LOG/f'audit-{limit}.json')
    checked=read(LOG/f'attempts-{limit}.json')
    assert [r['id'] for r in checked]==select()[:limit]
    assert [r['id'] for r in checked if r['accepted']]==[r['id'] for r in rows]
    passed=[r for r in rows if r['ok']]
    assert all(r['replayed'] for r in passed)
    for key in ['id','state','video']:assert len(set(r[key] for r in passed))==len(passed)
    dest=OUT/f'cache-{limit}.zip'
    with zipfile.ZipFile(dest.with_suffix('.part'),'w') as z:
        for row in passed:
            i=row['id']
            path=OUT/'native'/f'{i}.npz'
            assert sha(path)==row['native'] and sha(OUT/'clips'/f'{i}.zip')==row['zip']
            with np.load(path) as f,np.load(OUT/'raw'/path.name) as d:
                np.testing.assert_array_equal(f['u'][:row['steps']],d['cmd'])
                assert str(f['state'])==row['state']==str(d['state_sha'])
                buf=io.BytesIO()
                np.savez_compressed(buf,**dict(f),contact=contact(d))
                row['cache']=sha256(buf.getvalue()).hexdigest()
                z.writestr(path.name,buf.getvalue())
        z.writestr('manifest.json',json.dumps(passed))
    with zipfile.ZipFile(dest.with_suffix('.part')) as z:
        assert len(z.namelist())==len(passed)+1 and z.testzip() is None
    dest.with_suffix('.part').replace(dest)
    print('packed',len(passed),dest.stat().st_size,sha(dest))
if __name__=='__main__':pack(int(sys.argv[1]))
