"""Paired passive hold and ball impact assessment. No rescue or forced release."""
import copy,json,sys,argparse,multiprocessing as mp
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,mujoco
from envs.simulation.sphere_drop_scene import make_cylinder_sim
from envs.simulation.impact_solver import configure
from controllers.nominal import grasp_orientation
from controllers.recovery.action_map import TAU_OPEN,TAU_SECURE
from data_generation.oracles.plan_b.release_recatch import _action_from
from data_generation.oracles.plan_c.future_trajectory import launch_ball,pad_bilateral
from training.controlled_release import contacts
from envs.step_legal import step_legal

def plan(seed,n):
    rng=np.random.default_rng(seed)
    return [dict(id=i,target=rng.uniform([.46,-.14,.59],[.55,.14,.71]).tolist(),
                 wait=int(rng.integers(30,110)),offset_z=float(rng.uniform(-.005,.005)),
                 impact=dict(approach=str(rng.choice(['side','lateral'])),speed=float(rng.uniform(2,10)),
                             offset=float(rng.uniform(-.009,.009)),z_off=float(rng.uniform(-.027,-.009)))) for i in range(n)]

def init(lock):
    global base
    with lock:base=make_cylinder_sim()[0]

def clone(s):
    b=copy.copy(s);b.model=copy.copy(s.model);b.data=copy.copy(s.data);b.fsm=copy.deepcopy(s.fsm)
    return b

def drive(s,target,opened=False):
    v=np.clip(9*(np.asarray(target)-s.data.xpos[s.ids.hand_body]),-.24,.24)
    step_legal(s,_action_from(s,v,np.zeros(3),TAU_OPEN if opened else TAU_SECURE))

def prepare(c):
    s=configure(clone(base));s.fsm.r_des=grasp_orientation()
    low=[.5,0,.136+c['offset_z']]
    for target,opened in [([.5,0,.26],True),(low,True),([.5,0,.49],False),(c['target'],False)]:
        for _ in range(350):
            drive(s,target,opened)
            if np.linalg.norm(s.data.xpos[s.ids.hand_body]-target)<.004:break
        else:return None
        if target is low:
            for _ in range(24):drive(s,target)
    for _ in range(c['wait']):drive(s,c['target'])
    return s if pad_bilateral(s)['bilateral'] and not contacts(s)['ground_contacts'] else None

def measure(s,c,it,impact):
    s.model.opt.noslip_iterations=it
    if impact:launch_ball(s,**c['impact'])
    original=mujoco.mj_step
    rows=[]
    def observe(*args,**kw):
        original(*args,**kw)
        ct=contacts(s);pb=pad_bilateral(s);d=s.data
        rel=d.xmat[s.ids.hand_body].reshape(3,3).T@(d.xpos[s.ids.object_body]-d.xpos[s.ids.hand_body])
        rows.append((ct['robot_contacts'],ct['ground_contacts'],ct['ball_contacts'],pb['bilateral'],*rel))
    mujoco.mj_step=observe
    try:
        for _ in range(600):
            drive(s,c['target'])
            if any(x[1] for x in rows[-10:]):break
    finally:mujoco.mj_step=original
    a=np.asarray(rows);assert np.isfinite(a).all()
    ground=bool(a[:,1].any());hit=bool(a[:,2].any())
    free=np.flatnonzero(np.convolve(((a[:,0]+a[:,1])==0).astype(int),np.ones(10),'valid')==10)
    return dict(held=bool(len(a)==6000 and a[:,3].all() and not ground),ground=ground,hit=hit,
                detached=bool(len(free)),first_free_s=float(free[0]*.002) if len(free) else None,
                first_hit_s=float(np.argmax(a[:,2])*.002) if hit else None,
                drift_mm=float(np.linalg.norm(a[-1,4:]-a[0,4:])*1000)),a

def trial(args):
    c,out,phase=args
    path=out/f"{c['id']:03}"
    if phase=='hold':
        path.mkdir()
        s=prepare(c)
        if s is None:return dict(id=c['id'],ready=False)
        state=np.empty(mujoco.mj_stateSize(s.model,mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(s.model,s.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        np.savez(path/'start.npz',state=state,R=s.fsm.r_des)
    else:
        if not (path/'start.npz').exists():return dict(id=c['id'],ready=False)
        s=configure(clone(base));f=np.load(path/'start.npz')
        mujoco.mj_setState(s.model,s.data,f['state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        s.fsm.r_des=f['R'].copy()
    mujoco.mj_forward(s.model,s.data)
    r=dict(id=c['id'],ready=True)
    for it in (1,20):
        result,a=measure(clone(s),c,it,phase=='impact')
        r[str(it)]=result
        np.savez_compressed(path/f'{phase}_{it}.npz',trace=a)
    return r

def run(out,n,workers,seed):
    out.mkdir(parents=True);cases=plan(seed,n)
    def save(name,x):(out/name).write_text(json.dumps(x,indent=2))
    save('manifest.json',dict(seed=seed,cases=cases,seconds=12,dt=.002,preparation_iterations=20))
    summary={}
    with mp.Pool(workers,init,(mp.Lock(),)) as pool:
        for phase in ('hold','impact'):
            reports=[]
            for r in pool.imap_unordered(trial,[(c,out,phase) for c in cases]):
                reports.append(r);save(phase+'.json',reports)
                if len(reports)%10==0:print(phase,len(reports),flush=True)
            summary[phase]=dict(attempts=n,ready=sum(r['ready'] for r in reports))
            for it in ('1','20'):
                summary[phase][it]={k:sum(r[it][k] for r in reports if r['ready']) for k in ('held','ground','hit','detached')}
            save('summary.json',summary);print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--count',type=int,default=100)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=20261210)
    a=p.parse_args();run(a.out,a.count,a.workers,a.seed)
