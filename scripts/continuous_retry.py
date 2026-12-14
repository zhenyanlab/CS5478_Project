"""Continuous motion demo. Ground servo uses simulator pose. Air rescue uses RGB fusion."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,mujoco,torch
from training.cylinder_multidrop import contacts,pad_bilateral,hold_action,step_legal,_action_from,TAU_OPEN,TAU_SECURE,grasp_orientation,CylinderFusionHistory,SPHERE_CAMERA
from envs.simulation.sphere_drop_scene import make_cylinder_sim
from models.cylinder_fusion_policy import load_cylinder_fusion_policy

def simulate(out,seed,count):
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    _,predict,_=load_cylinder_fusion_policy('results/cylinder_fusion_20261209/model/best.pt')
    sim,_=make_cylinder_sim()
    d=sim.data
    hand=lambda:d.xpos[sim.ids.hand_body].copy()
    obj=lambda:d.xpos[sim.ids.object_body].copy()
    sim.fsm.r_des=grasp_orientation()
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA)
    rng=np.random.default_rng(seed)
    frames=[];events=[];previous=hold_action(-1);free=bil=0;ground=False
    import sys as _sys
    physics=[]
    original=mujoco.mj_step
    def observe(*args,**kw):
        original(*args,**kw)
        c=contacts(sim)
        physics.append((d.time,c['robot_contacts'],c['ground_contacts'],pad_bilateral(sim)['bilateral']))
    mujoco.mj_step=observe
    def tick(stage,target=None,opened=False,learn=False,fault=None,capture=False):
        nonlocal previous,free,bil,ground
        if capture or learn:sensor.capture(sim,previous)
        if learn:
            pred=predict(sensor.features(record=False));a=hold_action(1);a[:3]=pred[:3];a[6]=pred[3]
        else:
            v=np.clip(9*(target-hand()),-.24,.24)
            a=_action_from(sim,v,np.zeros(3),TAU_OPEN if opened else TAU_SECURE)
        previous=a.copy()
        d.xfrc_applied[sim.ids.object_body,:3]=0 if fault is None else fault
        if fault is not None:a[6]=-1
        step_legal(sim,a)
        c=contacts(sim);g=bool(c['ground_contacts']);b=bool(pad_bilateral(sim)['bilateral'])
        free=free+1 if not g and not c['robot_contacts'] else 0
        bil=bil+1 if b else 0;ground|=g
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
            target=np.r_[obj()[:2],obj()[2]+.106]
            move('Descend',target,True,.003)
            for _ in range(24):tick('Grip',target)
            if bil<4:continue
            move('Lift',np.r_[target[:2],.49])
            if bil>=5 and obj()[2]>.25:
                ground=False;return
        raise RuntimeError(('pickup failed',hand(),obj()))
    try:
        pickup()
        for i in range(count):
            target=np.array([rng.uniform(.46,.55),(-1)**i*rng.uniform(.08,.14),rng.uniform(.60,.71)])
            move('Move',target)
            for _ in range(int(rng.integers(40,110))):tick('Carry',target,capture=True)
            if ground or bil<5:raise RuntimeError(('lost during move',hand(),obj()))
            ground=False
            force=np.r_[rng.uniform(-.12,.12,2),0.]
            duration=int(rng.integers(2,6))
            e=dict(frame=len(frames),pose=hand().tolist(),force=force.tolist(),duration=duration)
            events.append(e)
            chasing=False
            for j in range(130):
                chasing|=free>=1
                tick('Release' if j<duration else 'Chase',target,learn=chasing,fault=force if j<duration else None,capture=True)
                if free:e['free']=True
                if ground or (chasing and bil>=5):break
            if not ground and bil>=5:
                anchor=hand()
                for _ in range(605):
                    tick('Hold',anchor)
                    if ground:break
            samples=np.asarray(physics[e['frame']*10:])
            air=np.convolve(((samples[:,1]+samples[:,2])==0).astype(int),np.ones(10),'valid').max()==10
            ground=bool(samples[:,2].any())
            e.update(end=len(frames),ground=ground,held=bool(not ground and len(samples)>=6000 and samples[-6000:,3].all() and air),free=bool(air))
            print(e,flush=True)
            if ground:pickup()
            elif not e['held']:raise RuntimeError('unstable')
        for _ in range(55):tick('Finish',hand())
    finally:
        mujoco.mj_step=original
        np.save(out/'physics.npy',physics)
        sensor.close()
        np.savez_compressed(out/'trace.npz',**dict(zip(['q','stage','round','ground','bil','free','hand','obj','action'],map(np.asarray,zip(*frames)))))
        (out/'events.json').write_text(json.dumps(events,indent=2))
if __name__=='__main__':simulate(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
