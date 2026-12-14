"""Paired moving impacts with identical start state and incoming direction."""
from moving_dataset import *
from train_moving import rebuild
from transport_path import path_for
from impact_intercept import kin
import shutil

def force(s):
    total=np.zeros(3)
    for i,c in enumerate(s.data.contact):
        a,b=s.model.geom_bodyid[c.geom]
        if {a,b}!={s.ball_body,s.ids.object_body}:continue
        wrench=np.zeros(6);mujoco.mj_contactForce(s.model,s.data,i,wrench)
        total+=(1 if b==s.ids.object_body else -1)*(c.frame.reshape(3,3).T@wrench[:3])
    return total

def measure(s,target,spec,dest=None):
    b=fork(s);launch=st.launch_ball(b,**spec)
    assert not any(b.ball_geom in c.geom for c in b.data.contact)
    m=Monitor(b);pre=[];forces=[]
    def watch(*args,**kw):
        m(*args,**kw);forces.append(force(b))
    with patch.object(mujoco,'mj_step',watch):
        for j in range(25):
            a=carry(b,target(j));pre.append(a);st.step_legal(b,a)
            if m.ground or m.free>=10:break
    f=np.asarray(forces);dt=b.model.opt.timestep
    row=dict(speed=float(np.linalg.norm(launch['v0'])),mass=float(b.model.body_mass[b.ball_body]),
             impulse=float(np.linalg.norm(f.sum(0))*dt),peak=float(np.linalg.norm(f,axis=1).max()),
             hit=m.hit,detached=bool(m.hit and not m.invalid and not m.ground and m.free>=10))
    if row['detached']:
        e,v,h,u,g=kin(b);row['rank']=float(np.linalg.norm(e+.08*(v-h)*[1,1,.35])+.05*abs(v[2])+.02*(1-abs(u[2])))
        if dest is not None:np.savez_compressed(dest,pre=pre,contacts=m.rows,q=b.data.qpos,actions=np.empty((0,7)),forces=f)
    return row

def group(job):
    root,out,i,factor,mass=job
    src=root/'train'/str(i);p=out/'train'/str(i);p.mkdir(parents=True)
    shutil.copy2(src/'start.npz',p/'start.npz')
    initial,warm=rebuild(p);s=fork(initial)
    for a in warm:st.step_legal(s,a)
    with np.load(p/'start.npz') as f:_,target=path_for(f)
    old=json.loads((src/'cases.json').read_text())
    random=set(np.random.default_rng([50,i]).choice(len(old),24,replace=False).tolist())
    selected={r['id'] for r in sorted((r for r in old if r['status']=='eligible'),key=lambda r:r['rank'])[:3]}
    rows=[]
    for r in old:
        k=r['id'];spec=dict(r['spec'],velocity_scale=factor)
        if mass is not None:spec['ball_mass_kg']=mass
        row=dict(id=k,spec=spec,status='unused',random=k in random,selected=k in selected);rows.append(row)
        if k not in random|selected:continue
        a=measure(s,target,r['spec']);b=measure(s,target,spec,p/f'{k}.npz')
        assert b['mass']==(mass or a['mass']) and np.isclose(b['speed'],factor*a['speed'])
        row.update(before=a,after=b,status='eligible' if b['detached'] else 'not_triggered')
        if b['detached']:row['rank']=b['rank']
    (p/'cases.json').write_text(json.dumps(rows))
    return i,sum(r['status']=='eligible' for r in rows)

if __name__=='__main__':
    root,out=map(Path,sys.argv[1:3]);factor=float(sys.argv[3]);out.mkdir()
    cfg=json.loads((root/'plan.json').read_text());cfg['velocity_scale']=factor
    mass=float(sys.argv[4]) if len(sys.argv)>4 else None
    cfg['ball_mass_kg']=mass
    (out/'plan.json').write_text(json.dumps(cfg))
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for r in pool.imap_unordered(group,[(root,out,i,factor,mass) for i in cfg['ids']]):print(r,flush=True)
