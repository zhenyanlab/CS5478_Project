"""Reproduce 54-D causal observations, compare CSV against physics and pool actual RGB losslessly for Joint.forward."""
import sys,os,io,zipfile,json,hashlib,time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
base=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(base/'stable109'),str(base/'fresh108'),str(base/'stable103'),str(base/'joint105'),str(base/'check104')]
import generate109 as g
from fresh108 import transport
from merge109 import table,check
from training.visual_release import read_tactile, observe_observable, ObservableObsState
from pack_position_data import digest
import numpy as np,mujoco

def init(lock,lib):
    global av
    sys.path.insert(0,lib)
    import av
    g.st.init(lock)

def pool(rgb):
    return rgb.reshape(-1,64,4,64,4,3).sum(axis=(2,4),dtype=np.int16).transpose(0,3,1,2)

def timestamps(n):
    if n<=0:raise ValueError('empty pursuit')
    return list(range(-140,20*n,20))

def observation(b,u,history):
    s=g.fork(b);m,d,ids=s.model,s.data,s.ids
    mujoco.mj_forward(m,d)
    _,t=read_tactile(m,d,ids)
    obs=observe_observable(m,d,ids,s.fsm,t,history)
    pos,vel=g.pose(s)
    return np.r_[obs,u,d.qpos[m.jnt_qposadr[ids.arm_jnt]],d.qvel[ids.arm_dof],pos,vel].astype(np.float32)

def reconstruct(d,controls,row,frames,*,seven=False,inspect=None,grid=None):
    t=int(d['t']);n=len(d['cmd']);warm=len(d['warm']);a0=warm+(t+9)//10
    a=controls[a0:a0+n]
    assert (seven or not a[:,3:6].any()) and a[-1,6]>0 and a[:,6].min()<0
    np.testing.assert_array_equal(controls,np.vstack([d['warm'],d['ap'][:a0-warm],d['cmd'],d['outcome_actions']]))
    hist=ObservableObsState(.02);seen=[];clock=[];snap=[]
    def record(b,u):
        seen.append(observation(b,u,hist));clock.append(b.data.time)
    if 'x' in d:
        s=g.restore(d['x'],d['R'])
        start=-warm*10
        def monitor(b):
            nonlocal start
            start+=1
            if start>t:return
            if start>=t-70 and (t-start)%10==0:
                np.testing.assert_array_equal(b.data.qpos,d['hist'][warm*10+start-1])
                record(b,u)
            if start==t:snap.append(g.fork(b))
        for u in controls[:warm]:g.st.step_legal(s,u,after_substep=monitor)
        g.st.launch_ball(s,**json.loads(str(d['spec'])))
        for u in controls[warm:a0]:g.st.step_legal(s,u,after_substep=monitor)
        s=snap[0]
    else:
        snaps,arr,meta=transport(int(str(d['seed'])))
        for k in range(t-70,t+1,10):record(*snaps[k])
        s=snaps[t][0]
    assert len(seen)==8 and abs(s.model.body_mass[s.ball_body]-.08)<1e-10
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==row[23]==str(d['state_sha'])
    pre=d['pre'];post=d['post'];h=len(post)
    assert not pre[-1,0] and pre[warm*10+int(d['h'])-1,2] and not pre[:,1].any()
    assert int(d['h'])<t and not post[:,1].any() and not post[:-1,3].any() and post[-1,3]
    assert d['outcome_contacts'].shape==(501,4)
    assert d['outcome_contacts'][:,3].all() and not d['outcome_contacts'][:,1].any()
    assert 2*h==int(row[7]) and n==int(row[8])
    # Compute the largest pad clearance only on completely robot-free substeps.
    m=s.model;ids=s.ids;tmp=mujoco.MjData(m)
    pads=np.flatnonzero(np.isin(m.geom_bodyid,[ids.left_body,ids.right_body]) & (m.geom_contype!=0) & (m.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
    free=[];gap=0.;step=0
    def watch(b):
        nonlocal step,gap
        if step>h+500:return
        if grid is not None and step%10==0 and step//10<n+13:
            j=step//10
            obs=observation(b,controls[a0+j-1],hist) if n<=j<n+10 else None
            grid(j,b,obs)
        if inspect is not None and (step==h or (step<h and step%10==0)):inspect(b)
        c=g.fast_contact(b)
        if step<=h:
            if step==0:assert not c[0] and not c[1]
            else:assert np.array_equal(c,post[step-1])
            free.append(not c[0] and not c[1])
            if free[-1]:
                tmp.qpos[:]=b.data.qpos
                mujoco.mj_kinematics(m,tmp)
                gap=max(gap,1000*min(mujoco.mj_geomDistance(m,tmp,int(k),ids.object_geom,1.,None) for k in pads))
        if step>=h:
            assert c[3] and not c[1] and np.array_equal(c,d['outcome_contacts'][step-h])
            if (step-h)%10==0:assert np.array_equal(b.data.qpos,d['outcome_qpos'][(step-h)//10])
        step+=1
    watch(s)
    with g.recovery_opening(10):
        for j,u in enumerate(a):
            assert np.array_equal(s.data.qpos,d['chase'][j])
            if j:record(s,a[j-1])
            g.st.step_legal(s,u,after_substep=watch)
    for u in controls[a0+n:]:g.st.step_legal(s,u,after_substep=watch)
    assert step==h+501
    change=np.diff(np.r_[False,free,False].astype(int))
    ms=int(2*max(np.flatnonzero(change<0)-np.flatnonzero(change>0)))
    assert ms==int(row[5]) and ms>=20
    x=np.array(seen)
    assert x.shape==(n+7,54) and np.isfinite(x).all() and np.allclose(np.diff(clock),.02)
    assert np.allclose(x[:,27:34],np.array([frames[k][7:14] for k in timestamps(n)],float),atol=1e-6)
    return x,(a if seven else a[:,[0,1,2,6]]).astype(np.float32),gap

def batch(job):
    src,dest,first=job
    path=dest/f'{first}.npz'
    if path.exists():return first
    ids=[];obs=[];actions=[];images=[];gaps=[];sha=[];example=None
    with zipfile.ZipFile(src/'chunks'/f'{first}.zip') as z:
        for row in json.loads(z.read('records.json'))['rows']:
            key=int(row[0])-109000000
            assert key==first+len(ids)
            v,f,c=[z.read(k) for k in row[20:23]]
            check(v,f,c,row)
            frames=table(f)[1:];times={int(r[2]):r for r in frames}
            u=np.asarray([r[4:] for r in table(c)[1:]],float)
            with np.load(src/'raw'/f'{key}.npz') as a:d=dict(a)
            try:x,y,gap=reconstruct(d,u,row,times)
            except Exception as err:raise RuntimeError(key) from err
            wanted=timestamps(len(y));seq=[]
            with av.open(io.BytesIO(v)) as container:
                container.streams.video[0].thread_count=1
                for j,frame in enumerate(container.decode(video=0)):
                    assert frame.pts*frame.time_base*1000==int(frames[j][1])
                    if int(frames[j][2])!=wanted[len(seq)]:continue
                    seq.append(frame.to_ndarray(format='rgb24'))
                    if len(seq)==len(wanted):break
            assert len(seq)==len(wanted)
            rgb=np.stack(seq)
            assert rgb.shape==(len(y)+7,256,256,3)
            if first==10038 and not ids:
                np.savez(dest/'example.npz',rgb=rgb[None,:8],state=x[None,:8],step=np.array([0]))
            ids.append(key);obs.append(x);actions.append(y);images.append(pool(rgb));gaps.append(gap);sha.append(row[24])
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,ids=ids,obs=np.concatenate(obs),u=np.concatenate(actions),ns=list(map(len,actions)),
                            sums=np.concatenate(images),gap=gaps,sha=sha)
    path.with_suffix('.tmp').replace(path)
    return first

def run(out,lib,side,workers,limit):
    src=out.parent/'stable109';dest=out/'prepared';dest.mkdir(exist_ok=True,parents=True)
    ids=list(range(10038,14038,25)) if side=='local' else [10001,10026,*range(14038,20038,25)]
    ids=ids[:limit] if limit else ids
    tm=time.time()
    with g.mp.Pool(workers,init,(g.mp.Lock(),lib)) as p:
        for i,k in enumerate(p.imap_unordered(batch,[(src,dest,i) for i in ids]),1):
            if i%10==0 or i==1 or i==len(ids):print(i,len(ids),k,round(time.time()-tm,1),flush=True)
    if side=='local' and not limit:
        with zipfile.ZipFile(out/'local.zip','w',allowZip64=True) as z:
            for i in ids:z.write(dest/f'{i}.npz',f'{i}.npz')
            z.write(dest/'example.npz','example.npz')
        print(digest(out/'local.zip'),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
