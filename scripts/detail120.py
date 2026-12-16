"""Recover exact 2x2 RGB sums; verify against every frozen 4x4 sum and action."""
from pathlib import Path
import sys,os,time,io,zipfile,json,multiprocessing as mp
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def init(root,lib,lock):
    global p,av,ctx,np,base
    base=Path(root)
    sys.path[:0]=[str(base/'forecast115'),lib]
    import prepare115 as p, av,numpy as np
    with lock:ctx=p.encode109.create()

def work(k):
    src=base/('wrist114' if k<115001 else 'forecast115')
    dest=base/'detail120'/f'{k}.npz'
    if dest.exists():return k
    with np.load(base/'forecast115'/'prepared'/dest.name) as ref:
        low=ref['rgb'];u=ref['u'];obs=ref['obs'];ids=ref['audit'][:,0].astype(int)
    pos=j=0;stack=[];diff=[]
    with zipfile.ZipFile(src/'chunks'/f'{k}.zip') as z:
        rows=json.loads(z.read('records.json'))['rows']
        assert len(rows)==len(ids)==25
        for row,i in zip(rows,ids):
            assert int(row[0])==i
            with np.load(src/'raw'/f'{i-109000000}.npz') as a:d=dict(a)
            n=len(d['cmd']);pics=[]
            def grid(t,b,x):
                if x is not None:pics.append(p.encode109.render(ctx,b.data.qpos))
            frames=p.table(z.read(row[21]))[1:]
            co=np.array([v[4:] for v in p.table(z.read(row[22]))[1:]],float)
            x,a,gap=p.reconstruct(d,co,row,{int(f[2]):f for f in frames},seven=True,grid=grid)
            assert len(pics)==10 and gap>=1
            np.testing.assert_array_equal(np.vstack([a,d['outcome_actions'][:10]]),u[j:j+n+10])
            np.testing.assert_allclose(obs[pos:pos+n+7],x,atol=1e-6)
            seq=[];ts=p.timestamps(n)
            with av.open(io.BytesIO(z.read(row[20]))) as v:
                v.streams.video[0].thread_count=1
                for f,r in zip(v.decode(video=0),frames):
                    assert f.pts*f.time_base*1000==int(r[1])
                    if int(r[2])==ts[len(seq)]:seq.append(f.to_ndarray(format='rgb24'))
                    if len(seq)==len(ts):break
            assert len(seq)==len(ts)
            rgb=np.stack(seq+pics)
            high=rgb.reshape(-1,128,2,128,2,3).sum((2,4),dtype=np.int16).transpose(0,3,1,2)
            down=high.reshape(-1,3,64,2,64,2).sum((3,5),dtype=np.int16)
            np.testing.assert_array_equal(down,p.pool(rgb))
            np.testing.assert_array_equal(down[:n+7],low[pos:pos+n+7])
            error=np.abs(down[n+7:]-low[pos+n+7:pos+n+17])
            diff.append([np.count_nonzero(error),error.max(),error.sum()])
            stack.append(high);pos+=n+17;j+=n+10
    assert pos==len(low) and j==len(u)
    with dest.with_suffix('.part').open('wb') as fp:np.savez_compressed(fp,rgb=np.concatenate(stack),ids=ids,post_diff=diff)
    dest.with_suffix('.part').replace(dest)
    return k

if __name__=='__main__':
    root=Path(sys.argv[1]);side=sys.argv[2];lib=sys.argv[3]
    (root/'detail120').mkdir(exist_ok=True)
    plan=json.loads((root/'forecast115/plan.json').read_bytes())
    keys=[i for i,folder,_ in plan['batches'] if (folder=='local')==(side=='local')]
    keys=[k for k in keys if not (root/'detail120'/f'{k}.npz').exists()]
    start=time.time()
    with mp.Pool(int(sys.argv[4]),init,(root,lib,mp.Lock())) as pool:
        for j,k in enumerate(pool.imap_unordered(work,keys),1):
            if j<=2 or j%10==0 or j==len(keys):print(k,j,len(keys),round(time.time()-start,2),flush=True)
