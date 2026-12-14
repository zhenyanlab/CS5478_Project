"""Replay the recorded five-impact trial and branch identical pre-impact holds without a ball."""
import copy,json,sys
from pathlib import Path
import numpy as np
from impact_retry import make_cylinder_sim,grasp_orientation,step_legal,_action_from,TAU_SECURE,contacts,pad_bilateral
from data_generation.oracles.plan_c.future_trajectory import launch_ball
from envs.simulation.impact_ball import apply_ball_free_state

p=Path(sys.argv[1])
seed=int(sys.argv[2])
rng=np.random.default_rng(seed)
z=np.load(p/'trace.npz')
events=json.loads((p/'events.json').read_text())
starts={x['frame']:x for x in events}
ends={x['end'] for x in events if x['ground']}
sim,_=make_cylinder_sim()
for j in sim.ids.finger_jnt:
    sim.model.jnt_solref[j]=[.004,1.]
    sim.model.jnt_margin[j]=.003
sim.model.dof_damping[sim.ids.finger_dof]+=8.
sim.fsm.r_des=grasp_orientation()
d=sim.data
controls=[]
for i,(stage,action) in enumerate(zip(z['stage'],z['action'])):
    if i in ends:apply_ball_free_state(sim,np.array([5.,5.,1.]),np.zeros(3))
    if stage=='Align':
        if z['stage'][i-1]!='Align':
            axis=d.xmat[sim.ids.object_body].reshape(3,3)[:,2]
            angle=0 if abs(axis[2])>.7 else (np.arctan2(axis[1],axis[0])%np.pi)-np.pi/2
            angles=iter(np.linspace(0,angle,55))
        t=next(angles);c,s=np.cos(t),np.sin(t)
        sim.fsm.r_des=np.array([[c,-s,0],[s,c,0],[0,0,1]])@grasp_orientation()
    if i in starts:
        x=starts[i]
        target=np.array([rng.uniform(.46,.55),(-1)**len(controls)*rng.uniform(.08,.14),rng.uniform(.60,.71)])
        rng.integers(40,110);rng.choice(['lateral','lateral','side'])
        if 'target' in x:np.testing.assert_allclose(target,x['target'])
        rng.uniform(2,6.5)
        rng.uniform(-.009,.009);rng.uniform(-.028,-.009)
        from envs.simulation.object_dynamics import set_finger_object_sliding_mu
        import mujoco
        modes=['base','noslip','friction','grip','strong15','strong20'] if len(controls) in (2,4) else ['base']
        if '--strong-only' in sys.argv:modes=[v for v in modes if v.startswith('strong')]
        for mode in modes:
            b=copy.copy(sim);b.model=copy.copy(sim.model);b.data=copy.copy(d);b.fsm=copy.deepcopy(sim.fsm)
            if mode=='noslip':b.model.opt.noslip_iterations=20
            if mode.startswith('strong'):b.model.actuator_gainprm[7,0]*=float(mode[-2:])/10
            if mode=='friction':set_finger_object_sliding_mu(b.model,b.ids,2.)
            rows=[]
            for k in range(601):
                h=b.ids.hand_body;o=b.ids.object_body
                R=b.data.xmat[h].reshape(3,3)
                pos=(R.T@(b.data.xpos[o]-b.data.xpos[h])-[0,0,.103])*1000
                axis=R.T@b.data.xmat[o].reshape(3,3)[:,2]
                pb=pad_bilateral(b)
                rows.append([k*.02,*pos,*axis,pb['fnL'],pb['fnR'],*b.data.qpos[b.ids.finger_jnt]*1000,b.data.xpos[h,2]*1000])
                if contacts(b)['ground_contacts']:break
                v=np.clip(9*(target-b.data.xpos[h]),-.24,.24)
                step_legal(b,_action_from(b,v,np.zeros(3),TAU_SECURE if mode!='grip' else -10.))
            a=np.array(rows);np.savetxt(p/f'slip_{len(controls)+1}_{mode}.csv',a,delimiter=',',header='t,x_mm,y_mm,down_mm,ax,ay,az,left_N,right_N,left_mm,right_mm,hand_z_mm')
            print(len(controls)+1,mode,b.model.opt.noslip_iterations,'end',k*.02,'ground',bool(contacts(b)['ground_contacts']),flush=True)
            if mode=='base':
                for row in a[::100]:print(row.round(3),flush=True)
        controls.append(True)
        launch_ball(sim,**{k:x[k] for k in ('speed','approach','offset','z_off')})
    step_legal(sim,action)
    np.testing.assert_allclose(d.qpos,z['q'][i],rtol=0,atol=1e-8)
