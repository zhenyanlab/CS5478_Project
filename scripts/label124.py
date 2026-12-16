"""Recompute exact contact geometry from archived MuJoCo states. No new demonstration."""
from pathlib import Path
import sys,os,json,hashlib,time
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(root/'forecast115'),str(root/'stable109')]
import numpy as np,mujoco,multiprocessing as mp

def init(lock):
    global s
    import impact_stability as st
    st.init(lock)
    s=st.base

def frame(q):
    d=s.data;ids=s.ids
    d.qpos[:]=q
    mujoco.mj_kinematics(s.model,d)
    R=d.xmat[ids.hand_body].reshape(3,3).copy()
    h=d.xpos[ids.hand_body]+.103*R[:,2]
    return h,R,d.xpos[ids.object_body].copy(),d.xmat[ids.object_body].reshape(3,3)[:,2].copy()

def batch(job):
    base,key=job
    path=base/'forecast115/prepared'/f'{key}.npz'
    src=base/('wrist114' if key<115001 else 'forecast115')
    rows=[]
    with np.load(path) as z:
        audit=z['audit'];obs=z['obs'];u=z['u'];sha=z['sha'];y=z['y']
    f=j=0
    for i,r in enumerate(audit):
        ident=int(r[0]);n=int(r[1]);ms=int(r[6])
        assert ident==109000000+key+i and 0<=20*n-ms<20
        with np.load(src/'raw'/f'{key+i}.npz') as raw:
            qt=raw['outcome_qpos'][0];cmd=raw['cmd'];post=raw['post'];q=raw['chase']
            assert int(raw['outcome_ms'][0])==ms==2*len(post) and str(raw['state_sha'])==sha[i]
            assert not post[:-1,3].any() and post[-1,3] and not post[:,1].any()
            c=raw['outcome_contacts']
            assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
        np.testing.assert_array_equal(cmd,u[j:j+n])
        h,R,o,a=frame(qt)
        # Actual offsets and axis at the contact substep, in each pre-contact wrist frame.
        for k in range(max(0,n-3),n):
            p,B,x,b=frame(q[k])
            np.testing.assert_allclose(p,obs[f+7+k,48:51],atol=2e-6)
            np.testing.assert_allclose(abs(b@B@y[j+k,21:24]),1.,atol=2e-6)
            dt=(ms-20*k)*.001
            assert .001<dt<=.060001
            # Mean relative translational velocity, not the post-impact impulse.
            rows.append(np.r_[ident,k,dt,B.T@(o-h),B.T@a,B.T@R[:,1],B.T@((o-h)-(x-p))/dt])
        f+=n+17;j+=n+10
    assert f==len(obs) and j==len(u)
    return np.stack(rows)

if __name__=='__main__':
    base=Path(sys.argv[1]);side=sys.argv[2]
    plan=json.loads((base/'forecast115/plan.json').read_bytes())
    jobs=[(base,k) for k,place,_ in plan['batches'] if (place=='local')==(side=='local')]
    dest=base/'contact124';dest.mkdir(exist_ok=True)
    output=dest/f'{side}.npz'
    if output.exists():raise FileExistsError(output)
    tm=time.time()
    with mp.Pool(4,init,(mp.Lock(),)) as pool:rows=list(pool.imap(batch,jobs))
    data=np.concatenate(rows)
    assert np.isfinite(data).all() and len(np.unique(data[:,0]))==25*len(jobs)
    with output.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,rows=data,digest=hashlib.sha256(data.tobytes()).hexdigest())
    output.with_suffix('.part').replace(output)
    print(side,len(jobs),data.shape,round(time.time()-tm,1))
