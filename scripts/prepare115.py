"""Per-host replay. Causal inputs and training-only motion targets use different arrays."""
from pathlib import Path
import io,sys,time,zipfile,hashlib,shutil
import generate115
import encode109
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prep110 import g,np,reconstruct,table,pool,timestamps,digest
from merge109 import chunk
from prepare114 import snapshot

def init(lock,lib):
    global av,ctx
    sys.path.insert(0,lib)
    import av
    with lock:ctx=encode109.create()

def labels(rec):
    rows=[]
    for j,(obj,axis,h,v,R,omega) in enumerate(rec[:-3]):
        future=rec[j+1:j+4]
        # Use the current hand frame for all forecasts. An unoriented cylinder
        # is unchanged if both ends of the longitudinal axis are swapped.
        pos=np.concatenate([R.T@(o-h) for o,*_ in future])
        axes=np.concatenate([R.T@a*(1 if a@axis>=0 else -1) for _,a,*_ in future])
        rows.append(np.r_[pos,axes,R.T@v,R.T@axis,R.T@omega,axis@R[:,1]])
    y=np.array(rows,np.float32)
    assert y.shape==(len(rec)-3,28) and np.isfinite(y).all()
    np.testing.assert_allclose(np.linalg.norm(y[:,9:18].reshape(-1,3),axis=1),1,atol=1e-6)
    return y

def prepare(job):
    out,start=job
    src=out if start>=115001 else out.parent/'wrist114'
    part=out/'prepared'/f'{start}.npz'
    if part.is_file():return start
    path=src/'chunks'/f'{start}.zip'
    until=time.monotonic()+1800
    while not path.exists():
        if time.monotonic()>until:raise TimeoutError(path)
        time.sleep(4)
    if shutil.disk_usage(out).free<12*1024**3:raise RuntimeError('low disk')
    doc=chunk(path)
    assert len(doc['rows'])==25
    states=[];commands=[];pictures=[];targets=[];audit=[]
    with zipfile.ZipFile(path) as z:
        for r in doc['rows']:
            key=int(r[0])-109000000
            with np.load(src/'raw'/f'{key}.npz') as a:d=dict(a)
            n=len(d['cmd']);rec=[];obs=[];pics=[]
            def grid(j,b,x):
                assert j==len(rec)
                rec.append(snapshot(b))
                if x is not None:
                    obs.append(x);pics.append(encode109.render(ctx,b.data.qpos))
            video,ff,cc=[z.read(k) for k in r[20:23]]
            frames=table(ff)[1:];co=np.array([v[4:] for v in table(cc)[1:]],float)
            x,u,gap=reconstruct(d,co,r,{int(f[2]):f for f in frames},seven=True,grid=grid)
            assert len(rec)==n+13 and len(obs)==10 and gap>=1 and np.linalg.norm(u[:,3:6],axis=1).max()>=.02
            a=np.vstack([u,d['outcome_actions'][:10]])
            state=np.vstack([x,obs]);np.testing.assert_allclose(state[8:,27:34],a[:-1],atol=1e-6)
            assert np.all(a[n:,6]==1) and a.shape==(n+10,7) and np.isfinite(state).all()
            seq=[];times=set(timestamps(n))
            with av.open(io.BytesIO(video)) as v:
                v.streams.video[0].thread_count=1
                for f,row in zip(v.decode(video=0),frames,strict=True):
                    assert f.pts*f.time_base*1000==int(row[1]) and f.width==f.height==256
                    if int(row[2]) in times:seq.append(f.to_ndarray(format='rgb24'))
            assert len(seq)==n+7
            rgb=np.stack(seq+pics);y=labels(rec)
            states.append(state);commands.append(a);pictures.append(pool(rgb));targets.append(y)
            j0=len(co)-n-50
            hist=hashlib.sha256(co[j0-8:j0].tobytes()).hexdigest()
            hit=len(d['hist'])-int(d['t'])+int(d['h'])-1
            s=g.restore(d['x'],d['R']);s.data.qpos[:]=d['hist'][hit]
            g.mujoco.mj_kinematics(s.model,s.data)
            q=s.data.qpos[s.model.jnt_qposadr[s.ids.arm_jnt]]
            R=s.data.xmat[s.ids.hand_body].copy()
            assert abs(np.linalg.norm(R)-np.sqrt(3))<1e-6
            audit.append([int(r[0]),n,gap,int(key==doc['checked']),hist,int(d.get('correction_steps',0)),
                          int(r[7]),float(np.linalg.norm(y[:n,24:27],axis=1).max()),*q,*R,*d['velocity']])
            if key in [115001,119001]:
                np.savez(out/'example.npz',rgb=rgb[None,:8],state=state[None,:8],step=np.array([0]))
    with part.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,obs=np.concatenate(states),u=np.concatenate(commands),rgb=np.concatenate(pictures),
            y=np.concatenate(targets),audit=np.asarray(audit),sha=[r[23] for r in doc['rows']],
            video=[r[24] for r in doc['rows']],source=digest(path))
    part.with_suffix('.tmp').replace(part)
    return start

def main(out,lib,first,count,workers):
    (out/'prepared').mkdir(exist_ok=True)
    old=range(114001,114201,25) if first==115001 else range(114201,114501,25)
    keys=[*old,*range(first,first+count,25)]
    jobs=[(out,k) for k in keys if not (out/'prepared'/f'{k}.npz').exists()]
    tm=time.time()
    with g.mp.Pool(workers,init,(g.mp.Lock(),lib)) as p:
        for i,k in enumerate(p.imap_unordered(prepare,jobs)):
            print(k,i+1,'of',len(jobs),round(time.time()-tm,1),flush=True)
    assert all((out/'prepared'/f'{k}.npz').exists() for k in keys)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
