"""Offline replay of recorded decisions only. Never call a policy or create training rows."""
import sys,os,hashlib,time,json
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts')]
from fresh108 import transport,st,fork,mp,fast_contact,recovery_opening,score,np
import mujoco
from collect_random_positions import pose,carry
from evaluate_regrasp_attempts import openings
from search_corrective_grasps import measure
from pack_position_data import write,read,digest
from train_binary_grasp import first_event

def geometry(s):
    # Update kinematics on a copy, without changing integration or recorded contact.
    b=fork(s);d=b.data;m=b.model;ids=b.ids
    mujoco.mj_fwdPosition(m,d)
    hand,v=pose(b)
    point=d.xpos[ids.object_body];axis=d.xmat[ids.object_body].reshape(3,3)[:,2]
    jac=np.empty((3,m.nv))
    mujoco.mj_jac(m,d,jac,None,point,ids.object_body)
    dv=jac@d.qvel-v
    delta=1000*(point-hand)
    R=d.xmat[ids.hand_body].reshape(3,3)
    local=R.T@delta;local_v=R.T@dv
    return dict(radial_mm=float(np.linalg.norm(delta-axis*(axis@delta))),axial_mm=abs(float(axis@delta)),
        speed=float(np.linalg.norm(dv)),vz=float(dv[2]),aperture=width(s),
        angle=float(np.degrees(np.arcsin(np.clip(abs(R[:,1]@axis),0.,1.)))),
        **{f'd{a}':float(x) for a,x in zip('xyz',local)},**{f'v{a}_hand':float(x) for a,x in zip('xyz',local_v)})

def width(b):return float(1000*b.data.qpos[b.model.jnt_qposadr[b.ids.finger_jnt]].sum())

def closings(a):
    cmd=np.asarray(a)[:,6]
    return (20*(np.flatnonzero((cmd[1:]>0)&(cmd[:-1]<0))+1)).tolist()

def replay(s,z,who,ref,prior,ct,t):
    u=z[who+'_actions'];post=z[who+'_post']
    m=score(s,u,post,ct,t)
    e=first_event(post)
    assert e is not None and e[0]==len(post)-1 and e[1]==m['caught']
    n=2*len(post)
    close=closings(u)
    times={k for end in [*close,n] for k in range(end-60,end+1,20)}
    trace={k:prior[k] for k in times if k<0}
    if 0 in times:trace[0]=geometry(s)
    b=fork(s);rows=[];w=[width(s)]
    def capture(b):
        rows.append(fast_contact(b))
        k=2*len(rows)
        if k<=n:w.append(width(b))
        if k in times:trace[k]=geometry(b)
    with recovery_opening(10):
        for a in u:st.step_legal(b,a,after_substep=capture)
    np.testing.assert_array_equal(rows[:len(post)],post)
    assert set(trace)==times and len(w)==len(post)+1
    ex=measure(u,np.array(w))
    epochs,exc=openings(u,np.array(w),previous=1.)
    assert close==[int(j)*20 for j in epochs]
    fail=[]
    if m['caught']:
        if who=='model':
            with recovery_opening(10):
                for a in z['model_extra']:st.step_legal(b,a,after_substep=capture)
            for a in z['model_fixed']:st.step_legal(b,a,after_substep=capture)
        else:
            anchor=b.data.xpos[b.ids.hand_body].copy()
            for _ in range(50):st.step_legal(b,carry(b,anchor),after_substep=capture)
        hold=np.asarray(rows[len(post)-1:len(post)+500])
        np.testing.assert_array_equal(hold,z[who+'_hold'])
        if m['free_ms']<20:fail.append('free')
        if (ref['gap_mm'] if who=='model' else m['max_gap_mm'])<1:fail.append('gap')
        if not close or u[-1,6]<=0:fail.append('no_close')
        if exc and min(exc)<1:fail.append('too_narrow')
        if not ex and not any(k in fail for k in ['no_close','too_narrow']):fail.append('retry')
        stable=bool(hold[:,3].all() and not hold[:,1].any())
        if who=='model':
            assert m['free_ms']==ref['free_ms'] and ref['active']==(not fail)
            assert ref['stable']==(not fail and stable)
        else:assert stable and not fail
    else:
        fail.append('miss');stable=False
    if who=='model':assert m['caught']==ref['caught'] and m['ms']==ref['ms']
    def window(end):return [dict(ms=k,**trace[k]) for k in range(end-60,end+1,20)]
    return dict(ends=n,caught=m['caught'],stable_contact=stable,fail=fail,excursion=exc,
        free=m.get('free_ms'),close=close,attempts=[window(k) for k in close],
        contact=window(n) if m['caught'] else [],last_grip=float(u[-1,6]))

def case(job):
    src,r=job;i=r['index'];t=r['release']
    snaps,arr,meta=transport(r['seed'],range(t-30,t))
    assert meta['release']==t and meta['hit']['tick']==r['hit']['tick']
    s=snaps[t][0]
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==r['state_sha']
    prior={k:geometry(snaps[t+k//2][0]) for k in range(-60,0,2)}
    m=r['model'];category='stable' if m['stable'] else 'lost' if m['active'] else 'invalid' if m['caught'] else 'miss'
    with np.load(src/f'{i}.npz') as z:
        for k in ('pre','approach','contacts'):np.testing.assert_array_equal(arr[k],z[k])
        both={k:replay(s,z,k,m,prior,z['contacts'],t) for k in ('model','expert')}
    return dict(index=i,category=category,**both)

def run(out,src=None):
    src=out.parent/'round111' if src is None else src
    file=src/'results.json'
    data=read(file)
    rows=[r for r in data['rows'] if r['eligible']]
    assert len(rows)==data['summary']['eligible'] and len(rows)>0
    assert data['model']==digest(src/'catch.pt')
    out.mkdir(parents=True,exist_ok=True)
    tm=time.time();allrows=[]
    with mp.Pool(8,st.init,(mp.Lock(),)) as p:
        for row in p.imap(case,[(src/'eval'/data['run'],r) for r in rows]):
            allrows.append(row)
            if len(allrows)%20==0:print(len(allrows),round(time.time()-tm,1),flush=True)
    write(out/'replay.json',dict(source=digest(file),rows=allrows))
    print('verified',len(rows),round(time.time()-tm,1),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
