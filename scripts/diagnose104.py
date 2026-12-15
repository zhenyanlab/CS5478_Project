"""Replay first contact at 2 ms resolution and fork only the subsequent hold controller."""
import os,sys
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts')]
import mujoco
import numpy as np
from evaluate_active_catch import init,mp,history,fork,fast_contact,save_npz
from collect_random_positions import pose,st,carry,recovery_opening
from pack_position_data import read,write

def velocity(b):
    s=fork(b)
    mujoco.mj_fwdPosition(s.model,s.data)
    return pose(s)[1]

def metrics(b):
    s=fork(b)
    m,d,ids=s.model,s.data,s.ids
    mujoco.mj_fwdPosition(m,d)
    h,v=pose(s)
    point=d.xpos[ids.object_body]
    jac=np.empty((3,m.nv))
    mujoco.mj_jac(m,d,jac,None,point,ids.object_body)
    dv=jac@d.qvel-v
    axis=d.xmat[ids.object_body].reshape(3,3)[:,2]
    delta=(point-h)*1000
    f={ids.left_body:0.,ids.right_body:0.}
    force=np.empty(6)
    for i,c in enumerate(b.data.contact):
        a,z=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
        if z==ids.object_body:a,z=z,a
        if a==ids.object_body and z in f:
            mujoco.mj_contactForce(m,b.data,i,force)
            f[z]=max(f[z],abs(float(force[0])))
    return dict(relative_mps=float(np.linalg.norm(dv)),vertical_mps=float(dv[2]),
        radial_mm=float(np.linalg.norm(delta-(axis@delta)*axis)),axial_mm=float(abs(axis@delta)),
        weak_N=min(f.values()),strong_N=max(f.values()),speed_mps=float(np.linalg.norm(v)))

def check(trace,switch_ms):
    x=np.asarray(trace)
    if x.shape!=(501,4) or not x[0,3] or x[0,1]:raise ValueError("missing airborne catch or incomplete trace")
    lost=np.flatnonzero(~x[:,3].astype(bool))
    t=2*int(lost[0]) if len(lost) else None
    return dict(stable=t is None and not x[:,1].any().item(),lost_ms=t,
                before_hold=t is not None and t<=switch_ms,ground=bool(x[:,1].any()),
                fully_free=bool((x[:,0]==0).any()),recovered_end=bool(x[-1,3] and not x[:,1].any()))

def replay(initial,cmd,post,arrays,prefix):
    n=len(post)
    assert post[-1,3] and not post[:-1,3].any() and not post[:,1].any()
    assert 0<=len(cmd)*10-n<10
    s=fork(initial);obs=[];m={}
    def step(b):
        obs.append(fast_contact(b))
        if len(obs)==n:m.update(metrics(b))
    with recovery_opening(10):
        for a in cmd:st.step_legal(s,a,after_substep=step)
    np.testing.assert_array_equal(obs[:n],post)
    lag=2*(len(obs)-n)
    anchor=s.data.xpos[s.ids.hand_body].copy()
    v0=velocity(s)
    m.update(switch_ms=lag,last_close=bool(cmd[-1,6]>0))
    for mode in ('hold','smooth'):
        b=fork(s);trace=list(obs[n-1:]);actions=[]
        for j in range(50):
            if mode=='hold':a=carry(b,anchor)
            else:
                decay=np.exp(-.02*j/.05)
                pos=anchor+.05*(1-decay)*v0
                v=decay*v0+9*(pos-b.data.xpos[b.ids.hand_body])
                a=st._action_from(b,np.clip(v,-.24,.24),np.zeros(3),st.TAU_SECURE)
            actions.append(st.step_legal(b,a,after_substep=lambda sim:trace.append(fast_contact(sim))))
            if j==0:m[mode+'_dv20']=float(np.linalg.norm(velocity(b)-v0))
        trace=np.asarray(trace[:501],dtype=np.int16)
        arrays[prefix+mode+'_trace']=trace
        arrays[prefix+mode+'_actions']=np.asarray(actions)
        d=check(trace,lag)
        if mode=='hold':m.update(d)
        else:m['smooth']=d['stable']
    return m

def case(job):
    out,source,r,ref=job
    i=r['index'];g=r['group']
    with np.load(out.parent/'motion95'/'blind'/f'{i}.npz') as src:
        tick=int(src['release_tick'])
        snaps=history(source/'train'/str(g),src['pre'],src['approach'],r['strike'],src['contacts'],tick)
        a={}
        m=replay(snaps[tick][0],src['legacy_actions'],src['legacy_post'],a,'')
        assert all(m[k]==ref[k] for k in ['stable','ground','recovered_end'])
        save_npz(out/'diagnostics'/f'{g}.npz',**a)
        return dict(index=i,group=g,**m)

def run(out,workers):
    (out/'diagnostics').mkdir(exist_ok=True)
    old=out.parent/'motion95'
    source=Path(read(old/'blind_plan.json')['source'])
    ref={r['group']:r['results']['legacy'] for r in read(out.parent/'stable103'/'evaluation.json')['rows']}
    jobs=[(out,source,r,ref[r['group']]) for r in read(old/'blind_results.json')['rows'] if r['results']['legacy']['active']]
    with mp.Pool(workers,init,(mp.Lock(),)) as pool:
        rows=list(pool.imap(case,jobs,chunksize=2))
    counts={k:sum(int(r[k]) for r in rows) for k in ['stable','smooth','before_hold','ground','fully_free','recovered_end','last_close']}
    assert len(rows)==115 and counts['stable']==13
    write(out/'diagnosis.json',dict(counts=counts,rows=rows))
    print(counts)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
