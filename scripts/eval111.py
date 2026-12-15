"""Closed-loop extension: ten further decisions from the same rolling RGB/proprio history."""
from pathlib import Path
import sys
import fresh108 as f
from fresh108 import np,sim,fork,st,recovery_opening,fast_contact,score,rollout
from moving_dataset import carry
from settle111 import HOLD,offset
import mujoco

def replay(start,actions,post):
    b=fork(start);m=b.model;ids=b.ids
    pads=np.flatnonzero(np.isin(m.geom_bodyid,[ids.left_body,ids.right_body]) & (m.geom_contype!=0) & (m.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
    tmp=mujoco.MjData(m);contacts=[];gap=0.
    def observe(s):
        nonlocal gap
        c=fast_contact(s)
        if len(contacts)<=len(post) and not c[0] and not c[1]:
            tmp.qpos[:]=s.data.qpos
            mujoco.mj_kinematics(m,tmp)
            gap=max(gap,1000*min(mujoco.mj_geomDistance(m,tmp,int(k),ids.object_geom,1.,None) for k in pads))
        contacts.append(c)
    observe(b)
    with recovery_opening(10):
        for u in actions:st.step_legal(b,u,after_substep=observe)
    np.testing.assert_array_equal(contacts[1:len(post)+1],post)
    return b,contacts[len(post):],gap

def expert_ok(start,u,c):
    return replay(start,u,c)[2]>=1.

def expand_action(y):
    if y.shape==(7,):return y.copy()
    if y.shape!=(4,):raise ValueError('Unknown action size')
    u=np.zeros(7,dtype=np.float32)
    u[:3]=y[:3];u[6]=y[3]
    return u

def closed_loop(snaps,t,arr):
    sensor=sim.Sensor(camera=sim.FULL_ARM_CAMERA)
    sensor.renderer=sim.collector._renderer
    def capture(b,u):
        s=fork(b);mujoco.mj_forward(s.model,s.data)
        sensor.capture(s,u);sim.collector._renderer=sensor.renderer
    for k in range(t-70,t,10):capture(*snaps[k])
    start,prev=snaps[t]
    times=[]
    def action(b,j):
        nonlocal prev
        capture(b,prev)
        obs=sensor.features(record=False)
        times.append(float(obs['times'][-1]-start.data.time))
        y=sim.model(obs['images'],obs['proprio'],j)
        prev=expand_action(y)
        return prev
    a,p=rollout(start,action)
    arr.update(model_actions=a,model_post=p)
    stat=score(start,a,p,arr['contacts'],t)
    values=dict(caught=stat['caught'],active=stat['active'],stable=False,ms=stat['ms'],extra=0)
    b,held,gap=replay(start,a,p)
    if stat['caught']:
        wait=offset(len(a),2*len(p))
        assert len(held)==1+wait//2
        more=[]
        def observe(s):held.append(fast_contact(s))
        # No reset of image, joint, contact or action history on bilateral contact.
        with recovery_opening(10):
            for j in range(HOLD):
                u=action(b,len(a)+j)
                more.append(u.copy())
                st.step_legal(b,u,after_substep=observe)
        anchor=b.data.xpos[b.ids.hand_body].copy()
        fixed=[]
        for _ in range(50-HOLD):
            u=carry(b,anchor);fixed.append(u)
            st.step_legal(b,u,after_substep=observe)
        assert len(held)==501+wait//2
        c=np.array(held[:501])
        arr.update(model_hold=c,model_extra=np.asarray(more),model_fixed=np.asarray(fixed))
        ok=(c[:,3]>0)&(c[:,1]==0)
        active=bool(stat['active'] and gap>=1.)
        values.update(active=active,stable=bool(active and ok.all()),extra=len(more),wait=wait,
                      free_ms=stat['free_ms'],gap_mm=gap,first_loss_ms=None if ok.all() else int(2*np.where(~ok)[0][0]),
                      ground=bool(c[:,1].any()),open_after=int(sum(u[6]<0 for u in more)))
    assert len(times)==len(a)+values['extra']
    np.testing.assert_allclose(times,np.arange(len(times))*.02,atol=1e-8,rtol=0)
    arr['model_times']=np.array(times)
    return values

def case(job):
    return f.case(job,run_model=closed_loop,check_expert=expert_ok)

if __name__=='__main__':
    f.main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),worker=case)
