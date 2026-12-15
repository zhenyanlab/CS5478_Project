"""Independent moving grasps, successful air catches only. Store verified physics before encoding."""
import os,sys,time,json,secrets,hashlib
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(Path(__file__).resolve().parent.parent/'fresh108'),
              str(Path(__file__).resolve().parent.parent/'stable103')]
import numpy as np,mujoco
from fresh108 import st,mp,draw,fast_contact,pose,fork,trial,proposals,score,rollout,record_outcome,recovery_opening,save_npz
from moving_dataset import STATE,carry
from collect_random_positions import impact
from pack_position_data import read,write

def init(lock):
    global origin
    st.init(lock)
    # Begin at a physically lifted and clamped cylinder. Never move a body directly.
    for i in range(30):
        c=st.plan(1091214+i,1)[0]
        c.update(target=[.48,0.,.61],wait=35,offset_z=0.)
        origin=st.prepare(c)
        if origin is not None:return
    raise RuntimeError('initial grip')

def snapshot(b):
    x=np.empty(mujoco.mj_stateSize(b.model,STATE))
    mujoco.mj_getState(b.model,b.data,x,STATE)
    return x,b.fsm.r_des.copy()

def restore(x,R):
    s=st.configure(st.clone(st.base))
    mujoco.mj_setState(s.model,s.data,x,STATE);s.fsm.r_des=R.copy()
    mujoco.mj_forward(s.model,s.data)
    return s

def approach(rng):
    s=fork(origin)
    cfg,wrist,_=draw(rng)
    h=s.ids.hand_body
    start=s.data.xpos[h].copy()
    goal=rng.uniform([.32,-.24,.47],[.62,.24,.735])
    bends=rng.uniform([-.055,-.065,-.045],[.055,.065,.045])
    speed=rng.uniform(.09,.245)
    length=max(34,int(np.ceil(np.linalg.norm(goal-start)/(.02*speed))))
    aim=rng.normal(size=3);aim*=rng.uniform(.04,.22)/np.linalg.norm(aim)
    def path(j):
        t=min(1.,j/length)
        if j>length:return goal+aim*.02*(j-length)
        return start+t*(goal-start)+bends*np.sin(t*np.pi)
    # New path and wrist rotation for every accepted sample.
    moves=[]
    begin=length+int(rng.integers(1,19))
    for j in range(begin):
        a=carry(s,path(j))
        if j<length:a[3:6]=wrist*(1-np.cos(2*np.pi*(j+.5)/length))/(length*.02*4)
        if j==begin-12:
            x,R=snapshot(s)
            mujoco.mj_forward(s.model,s.data)
        st.step_legal(s,a)
        moves.append(a)
        if not fast_contact(s)[3]:return
    return s,path,begin,x,R,moves[-12:]

def launch(s,path,j,spec):
    result=impact(s,path,j,spec)
    if result is None:return
    start,ap,ct,t,hit=result
    if hit[0]>=t or np.linalg.norm(hit[2])<.012:return
    return start,ap,ct,t,hit

def prefix(x,R,warm,ap,spec,t):
    s=restore(x,R);q=[];pre=[];states=[]
    def watch(b):
        if states:return
        q.append(b.data.qpos.copy());pre.append(fast_contact(b))
        if len(pre)==len(warm)*10+t:states.append(fork(b))
    for a in warm:st.step_legal(s,a,after_substep=watch)
    st.launch_ball(s,**spec)
    assert abs(s.model.body_mass[s.ball_body]-.08)<1e-10
    for a in ap:
        st.step_legal(s,a,after_substep=watch)
        if states:break
    return states[0],np.asarray(q),np.asarray(pre)

def physical(start,ct,t,cmd):
    a,p=rollout(start,lambda s,j:cmd[j],len(cmd))
    assert len(a)==len(cmd)
    if not p[-1,3]:return
    # Quickly reject a transient pinch before paying for complete verification.
    b=fork(start);seen=[]
    def hook(s):
        seen.append(fast_contact(s))
    with recovery_opening(10):
        for u in a:st.step_legal(b,u,after_substep=hook)
    anchor=b.data.xpos[b.ids.hand_body].copy()
    for _ in range(3):
        if not all(r[3] and not r[1] for r in seen[len(p)-1:]):return
        st.step_legal(b,carry(b,anchor),after_substep=hook)
    if not all(r[3] and not r[1] for r in seen[len(p)-1:]):return
    stat=score(start,a,p,ct,t)
    if not stat['active']:return
    q=[]
    rec=record_outcome(fork(start),a,p,fast_contact,before=lambda b,j:q.append(b.data.qpos.copy()))
    c=rec['outcome_contacts']
    if not c[:,3].all() or c[:,1].any():return
    return a,p,stat,np.asarray(q),rec

def package(s,x,R,warm,ap,spec,t,hit,ct,candidate):
    a,p,stat,q,rec=candidate
    b,historyq,prefixct=prefix(x,R,warm,ap,spec,t)
    np.testing.assert_array_equal(s.data.qpos,b.data.qpos)
    np.testing.assert_array_equal(s.data.qvel,b.data.qvel)
    np.testing.assert_array_equal(prefixct[-t:],ct[:t])
    if not prefixct[:10*len(warm)+hit[0]-1,3].all() or prefixct[:,1].any():return
    assert not prefixct[-1,0] and prefixct[-t+hit[0]-1,2]
    assert np.array_equal(q[0],historyq[-1])
    assert np.all(np.asarray(warm)[:,6]>.999) and np.all(ap[:,6]>.999)
    sha=hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()
    return dict(x=x,R=R,warm=warm,ap=ap,spec=json.dumps(spec),t=t,h=hit[0],xyz=hit[1],
        joints=s.data.qpos[s.model.jnt_qposadr[s.ids.arm_jnt]],velocity=hit[2],state_sha=sha,
        hist=historyq,pre=prefixct,cmd=a,post=p,free=stat['free_ms'],gap=stat['max_gap_mm'],
        closes=len(stat['close_ms']),chase=q,**rec)

def one(job,*,propose=trial,validate=physical):
    out,index,entropy=job
    path=out/'raw'/f'{index}.npz'
    if path.exists():return index
    rng=np.random.default_rng([entropy,index])
    for attempt in range(1,1501):
        initpath=approach(rng)
        if initpath is None:continue
        s,target,begin,x,R,warm=initpath
        for l in range(6):
            if l:
                # Advance the undisturbed clamped arm to a different pose before any new draw.
                for j in range(int(rng.integers(5,15))):
                    u=carry(s,target(begin))
                    st.step_legal(s,u)
                    warm.append(u);begin+=1
                if not fast_contact(s)[3]:break
            spec=draw(rng)[2]
            rel=launch(s,target,begin,spec)
            if rel is None:continue
            b,ap,ct,t,hit=rel
            prev=ap[(t-1)//10]
            choices=list(proposals(int(rng.integers(0,2**48)),False))
            for k in [16,17,21,18,20,19,22,23,0,1,25,24,27,28,31,3]:
                with recovery_opening(10):
                    cmd=propose(b,prev,choices[k],observe=fast_contact)
                if cmd is None:continue
                candidate=validate(b,ct,t,cmd)
                if candidate is None:continue
                data=package(b,x,R,warm,ap,spec,t,hit,ct,candidate)
                if data is not None:
                    save_npz(path,**data,attempt=attempt)
                    return index
    raise RuntimeError(('no verified solution',index))

def run(out,first,count,workers,worker=one):
    (out/'raw').mkdir(exist_ok=True,parents=True)
    file=out/f'plan_{first}.json'
    if not file.exists():write(file,dict(entropy=secrets.randbits(128),first=first,count=count))
    meta=read(file);assert meta['count']==count
    t=time.time();n=0
    jobs=[(out,i,meta['entropy']) for i in range(first,first+count) if not (out/'raw'/f'{i}.npz').exists()]
    with mp.Pool(workers,init,(mp.Lock(),)) as pool:
        for i in pool.imap_unordered(worker,jobs,chunksize=1):
            n+=1
            if n%25==0 or n<=3 or n==len(jobs):
                print(n,'of',len(jobs),round(time.time()-t,1),flush=True)
    assert all((out/'raw'/f'{i}.npz').is_file() for i in range(first,first+count))
if __name__=='__main__':run(Path(sys.argv[1]),*map(int,sys.argv[2:]))
