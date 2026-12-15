"""Rotation-aware simulation expert. No state edits, all rollouts use the 7D actuator interface."""
import sys
from pathlib import Path
import generate109 as g
from generate109 import np,mujoco,st
from search_corrective_grasps import feedback,first_event,pinch_distance
from controllers.recovery.action_map import W_MAX,hand_translation,normalize_action,AIRBORNE_V3,grip_tau
from envs.simulation.grasp_quality import body_twist

def steering(axis,spin,r,rd,dt):
    # First-order estimate of the cylinder line direction at pad contact.
    goal=axis+dt*np.cross(spin,axis)
    goal=goal/np.linalg.norm(goal)
    y=r[:,1];z=r[:,2]
    # Solely a line is observable. Reversing the cylinder axis must not change the command.
    if z@goal<0:goal=-goal
    # Make the closing direction perpendicular to the cylinder, reduce tip skew.
    correction=-(goal@y)*np.cross(y,goal)+.32*np.cross(z,goal)
    velocity=rd.T@(10.*correction)
    return velocity*min(1.,2.2/max(1.e-8,np.linalg.norm(velocity)))

def steer(b,u,dt):
    d=b.data;ids=b.ids
    r=d.xmat[ids.hand_body].reshape(3,3);rd=b.fsm.r_des
    axis=d.xmat[ids.object_body].reshape(3,3)[:,2]
    _,spin=body_twist(b.model,d,ids.object_body)
    w=steering(axis,spin,r,rd,dt)
    # Compensate for the translation of the fingers about the wrist.
    v=hand_translation(u,AIRBORNE_V3)-.7*(r.T@np.cross(rd@w,.103*r[:,2]))
    return normalize_action(v,w,grip_tau(u[6]),AIRBORNE_V3)

def trial(initial,prev,params,observe=g.fast_contact):
    delay,first,reopen,final,look,gain,axis,match=params
    b=g.fork(initial);seq=[]
    for j in range(15):
        if j<delay:u=prev.copy()
        else:
            second=reopen is not None and j>=reopen
            ctl=(.04 if second else look,gain,1. if second else match,0.,-axis*.5 if second else axis,.025,.025,1.,.45)
            u=feedback(b,ctl,True,False)[0]
            u[6]=-1. if j<first or (second and j<final) else 1.
            u=steer(b,u,.035 if u[6]<0 else .018)
        seq.append(u.copy());recent=[]
        st.step_legal(b,u,after_substep=lambda s:recent.append(observe(s)))
        event=first_event(recent)
        if event is not None:
            if event[1] and u[6]>0 and j>=(final if reopen is not None else first):
                return np.stack(seq)
            return None
        if j>=3 and pinch_distance(b)>.18:return None

def validated(start,ct,t,cmd,*,physical=g.physical):
    if np.max(np.linalg.norm(cmd[:,3:6],axis=1))<.02:return
    candidate=physical(start,ct,t,cmd)
    if candidate is None:return
    a,p,stat,q,rec=candidate
    b=g.fork(start);m=b.model;ids=b.ids;tmp=mujoco.MjData(m)
    pads=np.flatnonzero(np.isin(m.geom_bodyid,[ids.left_body,ids.right_body]) & (m.geom_contype!=0) & (m.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
    gap=0.;k=0
    def monitor(s):
        nonlocal k,gap
        if k>len(p):return
        c=g.fast_contact(s)
        if k:assert np.array_equal(c,p[k-1])
        if not c[0] and not c[1]:
            tmp.qpos[:]=s.data.qpos
            mujoco.mj_kinematics(m,tmp)
            gap=max(gap,1000*min(mujoco.mj_geomDistance(m,tmp,int(i),ids.object_geom,1.,None) for i in pads))
        k+=1
    monitor(b)
    with g.recovery_opening(10):
        for u in a:st.step_legal(b,u,after_substep=monitor)
    if gap<1:return
    return candidate

def one(job):
    return g.one(job,propose=trial,validate=validated)
if __name__=='__main__':
    g.run(Path(sys.argv[1]),*map(int,sys.argv[2:]),worker=one)
