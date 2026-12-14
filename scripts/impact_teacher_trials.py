"""Check whether the existing expert can supply successful impact demonstrations."""
from impact_stability import (Path,sys,json,np,mujoco,configure,make_cylinder_sim,
    launch_ball,drive,contacts,pad_bilateral,step_legal,mp)
from data_generation.oracles.plan_c.future_trajectory import hold_action
from training.sphere_rescue import sphere_teacher

def init(lock):
    global sim
    with lock:sim=configure(make_cylinder_sim()[0])

def attempt(args):
    p,c,opening,*options=args
    early=bool(options and options[0])
    import copy
    s=copy.copy(sim);s.data=mujoco.MjData(s.model);s.fsm=copy.deepcopy(sim.fsm)
    f=np.load(p/f"{c['id']:03}"/'start.npz')
    mujoco.mj_setState(s.model,s.data,f['state'],mujoco.mjtState.mjSTATE_INTEGRATION)
    s.fsm.r_des=f['R'].copy();mujoco.mj_forward(s.model,s.data)
    launch_ball(s,**c['impact'])
    free=bil=0;ground=hit=detached=False;actions=[];trigger=None;anchor=None
    original=mujoco.mj_step
    def observe(*a,**kw):
        nonlocal free,bil,ground,hit,detached
        original(*a,**kw);ct=contacts(s)
        hit|=bool(ct['ball_contacts']);ground|=bool(ct['ground_contacts'])
        free=free+1 if not ct['robot_contacts'] and not ground else 0
        detached|=free>=10
        bil=bil+1 if pad_bilateral(s)['bilateral'] else 0
    mujoco.mj_step=observe
    try:
        for j in range(1300):
            if trigger is None and (free>=10 or (early and j>0 and bil==0)):trigger=j;bil=0
            if trigger is None:drive(s,c['target'])
            elif bil>=50:
                if anchor is None:anchor=s.data.xpos[s.ids.hand_body].copy()
                drive(s,anchor)
            else:
                a=sphere_teacher(s,len(actions),open_steps=opening)
                actions.append([j,*a[[0,1,2,6]].tolist()]);step_legal(s,a)
            if ground or (trigger is not None and bil>=6000):break
    finally:mujoco.mj_step=original
    retained=bool(hit and trigger is not None and not ground and bil>=6000)
    return dict(id=c['id'],open_steps=opening,hit=hit,trigger=trigger,ground=ground,early=early,
                detached=detached,prevented=retained and not detached,success=retained and detached,actions=actions)

if __name__=='__main__':
    early='--early' in sys.argv
    p=Path(sys.argv[1]);dest=p/('teacher_early.json' if early else 'teacher_train.json')
    if dest.exists():raise FileExistsError(dest)
    eligible=json.loads((p/'audit.json').read_text())['20']['detached_after_hit']
    cases=json.loads((p/'manifest.json').read_text())['cases']
    jobs=[(p,c,k,early) for c in cases if c['id']<70 and c['id'] in eligible for k in (2,1,0)]
    rows=[]
    with mp.Pool(4,init,(mp.Lock(),)) as pool:
        for r in pool.imap_unordered(attempt,jobs):
            rows.append(r);dest.write_text(json.dumps(rows))
    print(len(rows),sum(r['success'] for r in rows))
