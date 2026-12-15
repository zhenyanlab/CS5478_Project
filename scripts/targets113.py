"""Build training-only relative motion and contact targets from the audited successful trajectories."""
from pathlib import Path
import sys,os,hashlib,json,time
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(root/'round110'),str(root/'stable109'),str(root/'fresh108')]
from prep110 import g,np,mujoco,transport,digest

def geometry(s):
    b=g.fork(s);m,d,ids=b.model,b.data,b.ids
    mujoco.mj_fwdPosition(m,d)
    p,v=g.pose(b)
    obj=d.xpos[ids.object_body].copy()
    axis=d.xmat[ids.object_body].reshape(3,3)[:,2].copy()
    jac=np.empty((3,m.nv))
    mujoco.mj_jac(m,d,jac,None,obj,ids.object_body)
    return obj,axis,p,jac@d.qvel-v

def targets(path):
    with np.load(path) as f:
        a=f['cmd'];end=f['outcome_qpos'][0];n=len(a);t=int(f['t']);post=f['post']
        if 'x' in f:
            s,h,c=g.prefix(f['x'],f['R'],f['warm'],f['ap'],json.loads(str(f['spec'])),t)
            assert np.array_equal(c,f['pre']) and np.array_equal(h,f['hist'])
        else:s=transport(int(str(f['seed'])))[0][t][0]
        sha=hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()
        assert sha==str(f['state_sha']) and abs(s.model.body_mass[s.ball_body]-.08)<1e-10
        assert not post[:-1,3].any() and post[-1,3] and not post[:,1].any()
        held=f['outcome_contacts']
        assert held.shape==(501,4) and held[:,3].all() and not held[:,1].any()
        chase=f['chase']
    closes=np.flatnonzero((a[:-1,6]<0)&(a[1:,6]>0))+1
    assert len(closes) and a[-1,6]==1
    now=[];obs=[];goal=[]
    def watch(b):
        if len(obs)>=len(post):return
        obs.append(g.fast_contact(b))
        if len(obs)==len(post):
            assert np.array_equal(b.data.qpos,end)
            goal.append(geometry(b))
    with g.recovery_opening(10):
        for j,u in enumerate(a):
            assert np.array_equal(s.data.qpos,chase[j])
            now.append(geometry(s))
            g.st.step_legal(s,u,after_substep=watch)
    assert np.array_equal(obs,post)
    obj,axis,grip,_=goal[0]
    rel=obj-grip
    radial=rel-axis*np.dot(axis,rel)
    y=np.stack([np.r_[o-h,dv,obj-h,rel,radial,(len(post)*2-j*20)*.001] for j,(o,_,h,dv) in enumerate(now)])
    assert y.shape==(n,16) and np.isfinite(y).all() and np.min(y[:,-1])>0
    return int(path.stem),sha,n,int(closes[-1]),y.astype(np.float32),a[:,[0,1,2,6]]

def run(dest,side,workers,small):
    dest.mkdir(parents=True,exist_ok=True)
    ids=list(range(10038,14038)) if side=='local' else [*range(10001,10038),*range(14038,20038)]
    if small:ids=ids[:4]+ids[-4:]
    folder=dest.parent/'stable109/raw'
    rows=[];tm=time.time()
    with g.mp.Pool(workers,g.st.init,(g.mp.Lock(),)) as p:
        for v in p.imap(targets,[folder/f'{i}.npz' for i in ids],chunksize=3):
            rows.append(v)
            if len(rows)%500==0:print(len(rows),len(ids),round(time.time()-tm,1),flush=True)
    key,sha,n,close,y,u=zip(*rows)
    assert list(key)==ids and len(set(sha))==len(ids)
    path=dest/((side+'-sample' if small else side)+'.npz')
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,ids=ids,sha=sha,n=n,close=close,y=np.concatenate(y),u=np.concatenate(u))
    path.with_suffix('.tmp').replace(path)
    print(len(ids),sum(n),digest(path),round(time.time()-tm,1),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),'--sample' in sys.argv)
