"""Wide moving impact simulation. Hold the cylinder throughout the entire approach."""
from moving_dataset import *
from transport_path import path_for
from impact_intercept import kin

def run(job):
    out,i,n,seed,*options=job
    mixed=bool(options and options[0])
    heavy=len(options)>1 and options[1]=='heavy'
    split=options[2] if len(options)>2 else ('test' if mixed and i in TEST_GROUPS else 'train')
    natural=len(options)>3 and options[3]=='natural'
    if split not in ('train','test'):raise ValueError(split)
    rng=np.random.default_rng([seed if mixed else 49,i]);p=out/split/str(i);p.mkdir(parents=True,exist_ok=natural)
    s=st.prepare(st.plan(seed+i,1)[0])
    if natural and s is None:
        (p/'motion.json').write_text(json.dumps(dict(valid=False,reason='initial_grasp')))
        return i,'initial grasp failed',None
    omega=rng.uniform(.64,.83)*(-1 if i%2 else 1)
    cfg=dict(phase=rng.uniform(0,2*np.pi),omega=omega,tilt=rng.uniform(-1.15,1.15),
             first=-190-int(np.ceil(2*np.pi/(.02*abs(omega)))),origin=s.data.xpos[s.ids.hand_body].copy())
    if natural:
        assert heavy and n==1
        cfg.update(omega=rng.uniform(.5,1.05)*rng.choice([-1.,1.]),
                   first=-int(rng.integers(215,465)),center=rng.uniform([.44,-.04,.55],[.49,.04,.64]),
                   radii=rng.uniform([.09,.18,.055],[.15,.27,.105]),yaw=rng.uniform(-.8,.8),
                   vertical_ratio=rng.uniform(.7,1.6))
    first,target=path_for(cfg);m=Monitor(s);xyz=[];warm=[]
    with patch.object(mujoco,'mj_step',m):
        for j in range(first,0):
            if j==-10:
                state=np.empty(mujoco.mj_stateSize(s.model,STATE));mujoco.mj_getState(s.model,s.data,state,STATE)
            a=carry(s,target(j));st.step_legal(s,a)
            if j>=-10:warm.append(a)
            xyz.append(s.data.xpos[s.ids.hand_body].copy())
    span=np.ptp(xyz[180:],axis=0)
    b=fork(s);control=Monitor(b)
    with patch.object(mujoco,'mj_step',control):
        for j in range(25 if natural else 600):st.drive(b,target(j))
    valid=not (m.invalid or m.ground or control.invalid or control.ground) and (natural or np.all(span>[.22,.47,.16]))
    (p/'motion.json').write_text(json.dumps(dict(valid=bool(valid),span=span.tolist(),stable=not m.invalid,control=not control.invalid)))
    if not valid:return i,'unstable or short path',span
    np.savez_compressed(p/'start.npz',state=state,warm=warm,R=s.fsm.r_des,**cfg)
    rows=[]
    for k in range(n):
        spec=dict(approach=str(rng.choice(['lateral','lateral','side','oblique'])),speed=float(rng.uniform(8,15)),offset=float(rng.uniform(-.025,.025)),z_off=float(rng.uniform(-.04,-.005)))
        if k%3==0:spec.update(approach='lateral',offset=float(rng.uniform(-.022,-.015)),z_off=float(rng.uniform(-.019,-.012)),speed=float(rng.uniform(12,15)))
        if mixed and k%2:spec.update(ball_mass_kg=.08,velocity_scale=1.15)
        if heavy:
            spec.update(ball_mass_kg=.08,velocity_scale=1.15)
            if k%3==0:
                spec.update(speed=float(rng.uniform(8,15)),offset=float(rng.uniform(-.029,.029)),
                            z_off=float(rng.uniform(-.046,-.006)))
        if natural:
            spec=dict(approach='azimuth',heading_rad=float(rng.uniform(-np.pi,np.pi)),
                      elevation_rad=float(rng.uniform(-.40,.18)),speed=float(rng.uniform(8,15)),
                      offset=float(rng.uniform(-.027,.027)),z_off=float(rng.uniform(-.045,.005)),ball_mass_kg=.08)
        b=fork(s);st.launch_ball(b,**spec)
        if heavy and not np.isclose(b.model.body_mass[b.ball_body],.08,rtol=0,atol=1e-12):
            raise ValueError("Incorrect projectile mass")
        row=dict(id=k,spec=spec,status='overlap');rows.append(row)
        if any(b.ball_geom in c.geom for c in b.data.contact):continue
        m=Monitor(b);pre=[]
        with patch.object(mujoco,'mj_step',m):
            for j in range(25):
                a=carry(b,target(j));pre.append(a);st.step_legal(b,a)
                if m.free>=10 or m.invalid or m.ground or (j>=2 and not m.hit):break
        row['status']='not_triggered'
        if m.hit and not m.invalid and not m.ground and m.free>=10:
            e,v,h,u,g=kin(b)
            row.update(status='eligible',rank=float(np.linalg.norm(e+.08*(v-h)*[1,1,.35])+.05*abs(v[2])+.02*(1-abs(u[2]))))
            np.savez_compressed(p/f'{k}.npz',pre=pre,contacts=m.rows,q=b.data.qpos,actions=np.empty((0,7)))
    (p/'cases.json').write_text(json.dumps(rows))
    return i,sum(r['status']=='eligible' for r in rows),span

TEST_GROUPS=(2,5,7,11,14,17)

if __name__=='__main__':
    mixed='--fresh-mixed' in sys.argv
    out=Path(sys.argv[1]);out.mkdir();seed=52000 if mixed else 49000;n=int(sys.argv[2])
    groups=[1,2,3,5,6,7,10,11,13,14,15,17]
    (out/'plan.json').write_text(json.dumps(dict(seed=seed,n=n,ids=groups,test_groups=TEST_GROUPS if mixed else [])))
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for r in pool.imap_unordered(run,[(out,i,n,seed,mixed) for i in groups]):print(r,flush=True)
