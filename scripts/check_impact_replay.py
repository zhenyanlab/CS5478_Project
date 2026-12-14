"""Replay the recorded five-impact trial and branch identical pre-impact holds without a ball."""
import copy,json,sys
from pathlib import Path
import numpy as np
import mujoco
from unittest.mock import patch
from impact_retry import make_cylinder_sim,grasp_orientation,step_legal,_action_from,TAU_SECURE,contacts,pad_bilateral
from data_generation.oracles.plan_c.future_trajectory import launch_ball
from envs.simulation.impact_ball import apply_ball_free_state

p=Path(sys.argv[1])
from impact_retry import carry_target
cfg=json.loads((p/'solver.json').read_text()) if (p/'solver.json').exists() else {}
moving=not cfg.get('stationary',True)
seed=int(sys.argv[2])
rng=np.random.default_rng(seed)
z=np.load(p/'trace.npz')
events=json.loads((p/'events.json').read_text())
starts={x['frame']:x for x in events}
ends={x['end'] for x in events if x['ground']}
sim,_=make_cylinder_sim()
if (p/'solver.json').exists():
    sim.model.opt.noslip_iterations=json.loads((p/'solver.json').read_text())['iterations']
for j in sim.ids.finger_jnt:
    sim.model.jnt_solref[j]=[.004,1.]
    sim.model.jnt_margin[j]=.003
sim.model.dof_damping[sim.ids.finger_dof]+=8.
sim.fsm.r_des=grasp_orientation()
d=sim.data
controls=[]
original=mujoco.mj_step
def observe_control(*args,**kwargs):
    original(*args,**kwargs)
    samples.append(bool(pad_bilateral(branch)['bilateral']))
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
        if moving:target=carry_target((i-1)*.02,cfg['phase'],cfg['omega'],cfg.get('wide',False))
        if 'target' in x:np.testing.assert_allclose(target,x['target'])
        rng.uniform(2,6.5)
        rng.uniform(-.009,.009);rng.uniform(-.028,-.009)
        branch=copy.copy(sim);branch.data=copy.copy(d);branch.fsm=copy.deepcopy(sim.fsm)
        lost=ground=False
        first_ground=None;control_states=[branch.data.qpos.copy()]
        samples=[]
        for k in range(602):
            if moving:target=carry_target((i+k)*.02,cfg['phase'],cfg['omega'],cfg.get('wide',False))
            v=np.clip(9*(target-branch.data.xpos[sim.ids.hand_body]),-.24,.24)
            with patch.object(mujoco,'mj_step',observe_control):
                step_legal(branch,_action_from(branch,v,np.zeros(3),TAU_SECURE))
            control_states.append(branch.data.qpos.copy())
            lost|=not pad_bilateral(branch)['bilateral']
            ground|=bool(contacts(branch)['ground_contacts'])
            if ground and first_ground is None:first_ground=(k+1)*.02
        np.save(p/f'control_{i}.npy',control_states)
        controls.append(dict(lost_bilateral_at_control_sample=lost,ground=ground,first_ground_s=first_ground))
        controls[-1].update(physics_samples=len(samples),missing_bilateral_samples=samples.count(False))
        launch_ball(sim,**{k:x[k] for k in ('speed','approach','offset','z_off','velocity_scale','ball_mass_kg') if k in x})
    step_legal(sim,action)
    np.testing.assert_allclose(d.qpos,z['q'][i],rtol=0,atol=1e-8)
result=dict(replayed=len(z['q']),no_launch_12s_at_50Hz=controls)
(p/'replay.json').write_text(json.dumps(result,indent=2))
print(result)
