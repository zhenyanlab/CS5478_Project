"""Replay recorded everyday control inputs and recompute physics targets without prepare115.labels."""
import os,sys,time,json,hashlib,zipfile,multiprocessing as mp
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'fine120/probe'),str(here.parent/'forecast115')]
import numpy as np,mujoco
import prep110 as p
from merge109 import check,table

def init(lock):
    p.g.st.init(lock)

def state(b):
    # Independent, fresh kinematics. Do not touch the rollout state.
    m=b.model;d=mujoco.MjData(m)
    d.qpos[:]=b.data.qpos;d.qvel[:]=b.data.qvel
    mujoco.mj_forward(m,d)
    hand=b.ids.hand_body;obj=b.ids.object_body
    R=d.xmat[hand].reshape(3,3).copy()
    h=d.xpos[hand]+.103*R[:,2]
    a=d.xmat[obj].reshape(3,3)[:,2].copy()
    vh=np.empty(6);vo=np.empty(6)
    for body,v in [(hand,vh),(obj,vo)]:
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,body,v,0)
    v=vo[3:]+np.cross(vo[:3],d.xpos[obj]-d.xipos[obj])-vh[3:]-np.cross(vh[:3],h-d.xipos[hand])
    jac=np.empty((3,m.nv));other=np.empty_like(jac)
    mujoco.mj_jac(m,d,jac,None,d.xpos[obj],obj)
    mujoco.mj_jac(m,d,other,None,h,hand)
    assert np.max(abs(v-(jac-other)@d.qvel))<1e-8
    return d.xpos[obj].copy(),h,R,a,v,vo[:3].copy(),float(b.data.time)

def validate(series,y):
    o,h,R,axis,v,w,ts=map(np.asarray,zip(*series))
    n=len(y)
    assert len(ts)==n+3 and np.max(abs(np.diff(ts)-.020))<1e-8
    A=R[:n]
    def local(x):return np.einsum('nji,nj->ni',A,x)
    pos=np.stack([local(o[k:k+n]-h[:n]) for k in (1,2,3)],axis=1)
    axes=np.stack([local(axis[k:k+n]) for k in (1,2,3)],axis=1)
    axis0=local(axis[:n])
    def direction_error(a,b):return np.minimum(np.linalg.norm(a-b,axis=-1),np.linalg.norm(a+b,axis=-1))
    err=np.array([np.linalg.norm(y[:,:9].reshape(-1,3,3)-pos,axis=2).max(),
        direction_error(y[:,9:18].reshape(-1,3,3),axes).max(),
        np.linalg.norm(y[:,18:21]-local(v[:n]),axis=1).max(),
        direction_error(y[:,21:24],axis0).max(),
        np.linalg.norm(y[:,24:27]-local(w[:n]),axis=1).max(),
        np.max(np.abs(abs(y[:,27])-abs(axis0[:,1])))])
    assert np.all(err<[1e-6,1e-6,1e-5,1e-6,1e-4,1e-6]),err
    return err,local(o[:n]-h[:n])

def batch(job):
    root,k,sha,out=job
    dest=out/f'{k}.npz'
    if dest.exists():
        with np.load(dest) as z:assert str(z['source'])==sha
        return k
    src=root/('wrist114' if k<115001 else 'forecast115')
    file=root/'forecast115/prepared'/f'{k}.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
    with np.load(file) as z:
        obs,u,y,audit,states,video=[z[name] for name in ('obs','u','y','audit','sha','video')]
    f=j=0;errors=[];truth=[]
    with zipfile.ZipFile(src/'chunks'/f'{k}.zip') as z:
        rows=json.loads(z.read('records.json'))['rows']
        assert len(rows)==25
        for i,row in enumerate(rows):
            ident=int(row[0]);n=int(row[8])
            assert ident==109000000+k+i==int(audit[i,0]) and n==int(audit[i,1])
            assert states[i]==row[23] and video[i]==row[24]
            v,ff,cc=[z.read(name) for name in row[20:23]]
            check(v,ff,cc,row)
            frames=table(ff)[1:];co=np.asarray([r[4:] for r in table(cc)[1:]],float)
            with np.load(src/'raw'/f'{k+i}.npz') as src_data:d=dict(src_data)
            series=[];hold=[]
            def grid(t,b,x):
                assert t==len(series)
                series.append(state(b))
                if x is not None:hold.append(x)
            x,a,gap=p.reconstruct(d,co,row,{int(r[2]):r for r in frames},seven=True,grid=grid)
            assert float(row[6])==float(d['gap'])
            assert gap>=1 and abs(gap-float(audit[i,2]))<1e-6,(ident,gap,audit[i,2])
            history=np.vstack([x,hold])
            err_obs=float(np.max(abs(obs[f:f+n+17]-history)))
            assert err_obs<=1e-6,(ident,err_obs)
            np.testing.assert_array_equal(u[j:j+n+10],np.vstack([a,d['outcome_actions'][:10]]))
            err,xyz=validate(series,y[j:j+n+10])
            errors.append(np.r_[ident,n,err_obs,err])
            truth.append(xyz[:n])
            f+=n+17;j+=n+10
    assert f==len(obs) and j==len(y)==len(u)
    with dest.with_suffix('.tmp').open('wb') as fp:
        np.savez(fp,errors=np.stack(errors),current=np.vstack(truth),source=sha)
    dest.with_suffix('.tmp').replace(dest)
    return k

def main(root,side,count,limit):
    plan=json.loads((root/'forecast115/plan.json').read_bytes())
    out=root/'audit131'/side
    out.mkdir(exist_ok=True,parents=True)
    jobs=[(root,k,h,out) for k,where,h in plan['batches'] if where==side]
    if limit:jobs=jobs[:limit]
    start=time.time()
    with mp.Pool(count,init,(mp.Lock(),)) as pool:
        for i,key in enumerate(pool.imap_unordered(batch,jobs),1):
            if i==1 or i%10==0 or i==len(jobs):print(side,i,len(jobs),key,round(time.time()-start,1),flush=True)
    rows=[]
    for _,k,h,_ in jobs:
        with np.load(out/f'{k}.npz') as z:rows.append(z['errors'])
    a=np.vstack(rows)
    print('audited',len(a),int(a[:,1].sum()),a[:,2:].max(0),flush=True)
    if not limit:
        with zipfile.ZipFile(out.parent/(side+'.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            for _,k,h,_ in jobs:z.write(out/f'{k}.npz',f'{k}.npz')
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
