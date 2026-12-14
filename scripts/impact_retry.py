"""Continuous motion demo. Ground servo uses simulator pose. Air rescue uses RGB fusion."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,mujoco,torch
from training.cylinder_multidrop import contacts,pad_bilateral,hold_action,step_legal,_action_from,TAU_OPEN,TAU_SECURE,grasp_orientation,CylinderFusionHistory,SPHERE_CAMERA
from envs.simulation.sphere_drop_scene import make_cylinder_sim
from models.cylinder_fusion_policy import load_cylinder_fusion_policy

def carry_target(t,phase,omega,wide=False,tilt=.55):
    a=phase+omega*t
    if wide:return np.array([.46+.125*np.cos(a),.26*np.sin(a),.595-.095*np.cos(a+tilt)])
    return np.array([.49+.065*np.cos(a),.14*np.sin(a),.64+.055*np.cos(a+.4)])

def screen(sim,original,target_at,rng,speeds,path,ball_options=None):
    """Offline stress selection. Only the ball initial condition returns to the trial."""
    import copy
    from unittest.mock import patch
    from data_generation.oracles.plan_c.future_trajectory import launch_ball
    trials=[]
    best=None
    for _ in range(240):
        b=copy.copy(sim)
        b.data=copy.copy(sim.data)
        b.fsm=copy.deepcopy(sim.fsm)
        spec=dict(approach=str(rng.choice(['side','lateral','oblique','diagonal'])),
                  speed=float(rng.uniform(*speeds)),offset=float(rng.uniform(-.024,.024)),
                  z_off=float(rng.uniform(-.045,-.003)))
        spec.update(ball_options or {})
        row=dict(**spec,result='no separation')
        trials.append(row)
        launch_ball(b,**spec)
        if any(b.ball_geom in c.geom for c in b.data.contact):
            row['result']='initial contact'
            continue
        hit=False
        free=0
        invalid=False
        def observe(*args,**kw):
            nonlocal hit,free,invalid
            original(*args,**kw)
            c=contacts(b)
            hit |= bool(c['ball_contacts'])
            invalid |= bool(c['ground_contacts']) or (not hit and not c['robot_contacts'])
            free=0 if c['robot_contacts'] else free+1
        def advance(j):
            v=np.clip(9*(target_at(j)-b.data.xpos[b.ids.hand_body]),-.24,.24)
            step_legal(b,_action_from(b,v,np.zeros(3),TAU_SECURE))
        with patch.object(mujoco,'mj_step',observe):
            for j in range(16):
                advance(j)
                if invalid or free>=10 or (j>=2 and not hit):break
        if invalid or not hit or free<10:continue
        # Approximate landing under continued carry, without consulting recovery predictions.
        with patch.object(mujoco,'mj_step',original):
            for k in range(j+1,j+51):advance(k)
        xy=b.data.xpos[b.ids.object_body,:2]
        drift=np.linalg.norm(b.data.qvel[b.model.jnt_dofadr[b.ids.object_jnt]:][:2])
        score=float(np.linalg.norm(xy-[.47,0])+3*drift)
        row.update(result='detached',score=score,xy=xy.tolist())
        if best is None or score<best[0]:best=(score,spec)
        if score<.16:break
    path.write_text(json.dumps(trials,indent=2))
    if best is None:raise RuntimeError('No qualifying impact in search budget')
    print('screen',len(trials),best,flush=True)
    return best[1]

def simulate(out,seed,count,speed_range=(3,10),iterations=20,stationary=False,stress=False,
             checkpoint='results/cylinder_fusion_20261209/model/best.pt',wide=False,strong=False):
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    _,predict,_=load_cylinder_fusion_policy(checkpoint)
    from envs.simulation.impact_solver import configure
    sim=configure(make_cylinder_sim()[0],iterations)
    phase,omega=np.random.default_rng(seed+1000).uniform([0,.85],[2*np.pi,1.15])
    if wide:omega*=.72
    (out/'solver.json').write_text(json.dumps(dict(wide=wide,checkpoint=str(checkpoint),stress=stress,iterations=iterations,seed=seed,count=count,speed_range=speed_range,stationary=stationary,phase=phase,omega=omega)))
    d=sim.data
    hand=lambda:d.xpos[sim.ids.hand_body].copy()
    obj=lambda:d.xpos[sim.ids.object_body].copy()
    sim.fsm.r_des=grasp_orientation()
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA)
    rng=np.random.default_rng(seed)
    frames=[];events=[];previous=hold_action(-1);free=bil=0;ground=False
    from data_generation.oracles.plan_c.future_trajectory import launch_ball
    states=[]
    physics=[]
    original=mujoco.mj_step
    def observe(*args,**kw):
        nonlocal free,bil,ground
        assert not d.xfrc_applied[sim.ids.object_body].any()
        original(*args,**kw)
        c=contacts(sim)
        b=pad_bilateral(sim)['bilateral']
        free=free+1 if not c['robot_contacts'] and not c['ground_contacts'] else 0
        bil=bil+1 if b else 0
        ground|=bool(c['ground_contacts'])
        physics.append((d.time,c['robot_contacts'],c['ground_contacts'],b,c['ball_contacts'],*hand()))
        states.append(d.qpos.copy())
    mujoco.mj_step=observe
    def tick(stage,target=None,opened=False,learn=False,capture=False):
        nonlocal previous,free,bil,ground
        if capture or learn:sensor.capture(sim,previous)
        if learn:
            pred=predict(sensor.features(record=False));a=hold_action(1);a[:3]=pred[:3];a[6]=pred[3]
        else:
            v=np.clip(9*(target-hand()),-.24,.24)
            a=_action_from(sim,v,np.zeros(3),TAU_OPEN if opened else TAU_SECURE)
        previous=a.copy()
        step_legal(sim,a)
        c=contacts(sim);g=bool(c['ground_contacts']);b=bool(pad_bilateral(sim)['bilateral'])
        frames.append((d.qpos.copy(),stage,len(events),g,b,free,hand(),obj(),a.copy()))
    def move(stage,target,opened=False,tol=.006):
        for _ in range(350):
            tick(stage,target,opened)
            if np.linalg.norm(hand()-target)<tol:return
        raise RuntimeError((stage,hand(),target,obj()))
    def pickup():
        nonlocal ground
        for attempt in range(4):
            print('pickup',len(frames),hand(),obj(),flush=True)
            move('Approach',np.r_[hand()[:2],max(.26,hand()[2])],True)
            move('Approach',np.r_[obj()[:2],.26],True)
            axis=d.xmat[sim.ids.object_body].reshape(3,3)[:,2]
            angle=0 if abs(axis[2])>.7 else (np.arctan2(axis[1],axis[0]) % np.pi)-np.pi/2
            for t in np.linspace(0,angle,55):
                c,s=np.cos(t),np.sin(t)
                sim.fsm.r_des=np.array([[c,-s,0],[s,c,0],[0,0,1]])@grasp_orientation()
                tick('Align',np.r_[obj()[:2],.26],True)
            for _ in range(140):
                target=np.r_[obj()[:2],obj()[2]+.106]
                tick('Descend',target,True)
                if np.linalg.norm(hand()-target)<.004:break
            else:continue
            for _ in range(24):tick('Grip',target)
            if bil<4:continue
            move('Lift',np.r_[target[:2],.49])
            if bil>=50 and obj()[2]>.25:
                ground=False;return
        raise RuntimeError(('pickup failed',hand(),obj()))
    try:
        pickup()
        def moving():return carry_target(len(frames)*.02,phase,omega,wide)
        for i in range(count):
            target=np.array([rng.uniform(.46,.55),(-1)**i*rng.uniform(.08,.14),rng.uniform(.60,.71)])
            if stationary:move('Move',target)
            for _ in range(int(rng.integers(40,110))+(0 if stationary else (180+int(np.ceil(2*np.pi/(.02*omega))) if wide else 125))):
                if not stationary:target=moving()
                tick('Carry',target,capture=True)
            if ground or bil<50:raise RuntimeError(('lost during move',hand(),obj()))
            ground=False
            spec=dict(approach=str(rng.choice(['lateral','lateral','side'])),speed=float(rng.uniform(*speed_range)),offset=float(rng.uniform(-.009,.009)),z_off=float(rng.uniform(-.028,-.009)))
            ball_options=dict(ball_mass_kg=.08,velocity_scale=1.15) if strong else {}
            spec.update(ball_options)
            if stress:
                spec=screen(sim,original,lambda j:target if stationary else carry_target((len(frames)+j)*.02,phase,omega,wide),
                            np.random.default_rng([seed,i,973]),speed_range,out/f'search_{i}.json',ball_options)
            events.append(dict(frame=len(frames),pose=hand().tolist(),target=target.tolist(),**spec))
            e=events[-1]
            launch_ball(sim,**spec)
            chasing=False
            for j in range(900):
                if free>=10 and not chasing:
                    chasing=True
                    e.setdefault('trigger',len(frames))
                tick('Chase' if chasing else 'Impact',target if stationary else moving(),learn=chasing,capture=True)
                if ground:break
                if chasing and bil>=50:
                    chasing=False;target=hand()
                if bil>=6000 and j>=600:break
            a=np.asarray(physics[e['frame']*10:])
            hit=bool(a[:,4].any())
            air=bool(np.convolve(((a[:,1]+a[:,2])==0).astype(int),np.ones(10),'valid').max()==10)
            e.update(end=len(frames),hit=hit,free=air,ground=ground,held=bool(not ground and bil>=6000))
            print(e,flush=True)
            if ground:
                from envs.simulation.impact_ball import apply_ball_free_state
                apply_ball_free_state(sim,np.array([5.,5.,1.]),np.zeros(3))
                pickup()
            elif not e['held']:raise RuntimeError('unstable')
        for _ in range(55):tick('Finish',hand() if stationary else moving())
    finally:
        mujoco.mj_step=original
        np.save(out/'physics.npy',physics)
        np.save(out/'states.npy',states)
        sensor.close()
        np.savez_compressed(out/'trace.npz',**dict(zip(['q','stage','round','ground','bil','free','hand','obj','action'],map(np.asarray,zip(*frames)))))
        (out/'events.json').write_text(json.dumps(events,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('seed',type=int)
    parser.add_argument('count',type=int)
    parser.add_argument('--speed',type=float,nargs=2,default=(3,10))
    parser.add_argument('--iterations',type=int,choices=[1,20],default=20)
    parser.add_argument("--stationary",action="store_true")
    parser.add_argument('--stress',action='store_true',help='Screen impacts offline, unsuitable for unbiased evaluation')
    parser.add_argument('--checkpoint',default='results/cylinder_fusion_20261209/model/best.pt')
    parser.add_argument('--wide',action='store_true',help='Larger orbit and at least one full lap before impact')
    parser.add_argument('--strong',action='store_true',help='80 g ball and 1.15 times nominal launch velocity')
    args=parser.parse_args()
    if args.wide and args.stationary:parser.error('--wide requires motion')
    simulate(args.out,args.seed,args.count,args.speed,args.iterations,args.stationary,args.stress,args.checkpoint,args.wide,args.strong)
