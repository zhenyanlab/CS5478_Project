"""Moving impact dataset. Split by base trajectory before branching."""
import copy,json,sys,multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
import numpy as np,mujoco
import impact_stability as st
from impact_retry import carry_target,hold_action
from training.sphere_rescue import sphere_teacher

STATE=mujoco.mjtState.mjSTATE_INTEGRATION
def fork(s):
    b=copy.copy(s);b.data=copy.copy(s.data);b.fsm=copy.deepcopy(s.fsm)
    return b

def carry(s,t):
    v=np.clip(9*(t-s.data.xpos[s.ids.hand_body]),-.24,.24)
    return st._action_from(s,v,np.zeros(3),st.TAU_SECURE)

class Monitor:
    def __init__(self,s):
        self.s=s;self.step=mujoco.mj_step
        self.free=self.bil=0;self.ground=self.hit=self.invalid=False
        self.rows=[]
    def __call__(self,*args,**kw):
        self.step(*args,**kw)
        c=st.contacts(self.s);b=bool(st.pad_bilateral(self.s)['bilateral'])
        self.hit|=bool(c['ball_contacts']);self.ground|=bool(c['ground_contacts'])
        self.invalid|=not self.hit and not b
        self.free=self.free+1 if not c['robot_contacts'] and not self.ground else 0
        self.bil=self.bil+1 if b else 0
        self.rows.append([c['robot_contacts'],c['ground_contacts'],c['ball_contacts'],b])

def rescue(s,policy):
    m=Monitor(s);actions=[];anchor=None
    with patch.object(mujoco,'mj_step',m):
        for j in range(670):
            if m.bil>=50 and anchor is None:anchor=s.data.xpos[s.ids.hand_body].copy()
            if anchor is None:
                a=policy(s,j);actions.append(a.copy())
            else:a=carry(s,anchor)
            st.step_legal(s,a)
            if m.ground or m.bil>=6000 or (j>=60 and anchor is None):break
    return m.bil>=6000 and not m.ground,actions,m

def generate(job):
    root,i,n,seed=job
    rng=np.random.default_rng([seed,i]);p=root/('test' if i%4==0 else 'train')/str(i);p.mkdir(parents=True)
    s=st.prepare(st.plan(seed+i,1)[0])
    phase,omega=rng.uniform([0,.85],[6.28,1.15])
    target=lambda j:carry_target(.02*j,phase,omega)
    for j in range(-190,-10):st.drive(s,target(j))
    state=np.empty(mujoco.mj_stateSize(s.model,STATE));mujoco.mj_getState(s.model,s.data,state,STATE)
    warm=[]
    for j in range(-10,0):
        a=carry(s,target(j));warm.append(a);st.step_legal(s,a)
    np.savez_compressed(p/'start.npz',state=state,R=s.fsm.r_des,warm=warm,phase=phase,omega=omega)
    b=fork(s);m=Monitor(b)
    with patch.object(mujoco,'mj_step',m):
        for j in range(600):st.drive(b,target(j))
    if m.invalid or m.ground:raise RuntimeError(('unstable control',i))
    rows=[]
    for k in range(n):
        spec=dict(approach=str(rng.choice(['side','lateral','oblique','diagonal'])),speed=float(rng.uniform(5,15)),offset=float(rng.uniform(-.023,.023)),z_off=float(rng.uniform(-.045,-.003)))
        b=fork(s);st.launch_ball(b,**spec)
        row=dict(id=k,spec=spec,status='overlap');rows.append(row)
        if any(b.ball_geom in c.geom for c in b.data.contact):continue
        m=Monitor(b);pre=[]
        with patch.object(mujoco,'mj_step',m):
            for j in range(25):
                a=carry(b,target(j));pre.append(a);st.step_legal(b,a)
                if m.free>=10 or m.ground or m.invalid or (j>=2 and not m.hit):break
        row['status']='miss' if not m.hit else 'invalid' if m.invalid or m.ground else 'no_trigger'
        if m.hit and not m.invalid and not m.ground and m.free>=10:
            row['status']='failed';row['attempts']=[]
            for opening,gain in [(2,400),(1,400),(3,400),(2,26),(3,26),(4,45),(1,55),(0,45)]:
                ok,actions,post=rescue(fork(b),lambda x,j:sphere_teacher(x,j,gain=gain,open_steps=opening))
                row['attempts'].append([opening,gain,ok,post.ground])
                if ok:row['status']='caught';break
            np.savez_compressed(p/f'{k}.npz',pre=pre,contacts=m.rows,actions=actions,post=post.rows,q=b.data.qpos)
        (p/'cases.json').write_text(json.dumps(rows))
    (p/'cases.json').write_text(json.dumps(rows))
    from collections import Counter
    return i,Counter(r['status'] for r in rows)

if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(parents=True)
    groups,n,workers,seed=map(int,sys.argv[2:])
    (root/'plan.json').write_text(json.dumps(dict(groups=groups,n=n,seed=seed)))
    with mp.Pool(workers,st.init,(mp.Lock(),)) as pool:
        for result in pool.imap_unordered(generate,[(root,i,n,seed) for i in range(groups)]):print(result,flush=True)
