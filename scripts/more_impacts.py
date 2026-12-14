"""Additional impact simulations on training trajectories, with a frozen transfer baseline."""
from moving_dataset import *
from train_moving import rebuild
from impact_intercept import kin
from search_intercept import trial
import shutil
from collections import Counter

def generate_more(job):
    root,out,i,n=job
    p=out/'train'/str(i);p.mkdir(parents=True)
    shutil.copy2(root/'train'/str(i)/'start.npz',p/'start.npz')
    s,warm=rebuild(p);s=fork(s)
    for a in warm:st.step_legal(s,a)
    with np.load(p/'start.npz') as f:phase,omega=f['phase'],f['omega']
    target=lambda j:carry_target(.02*j,phase,omega)
    b=fork(s);m=Monitor(b)
    with patch.object(mujoco,'mj_step',m):
        for j in range(600):st.drive(b,target(j))
    assert not m.invalid and not m.ground
    base=json.loads((root/'train/9/cases.json').read_text())[42]['spec']
    with np.load(root.parent/'intercept46/9_42.npz') as f:demo=f['actions']
    rng=np.random.default_rng([4711,i]);rows=[]
    for k in range(n):
        spec=base.copy()
        if k<n//2:
            scale=10**rng.uniform(-3,0)
            for key,width in zip(('speed','offset','z_off'),(1.,.004,.004)):
                spec[key]+=float(rng.uniform(-1,1)*width*scale)
            band='near'
        else:
            spec=dict(approach=str(rng.choice(['side','oblique','lateral','lateral'])),speed=float(rng.uniform(7,15)),offset=float(rng.uniform(-.027,.027)),z_off=float(rng.uniform(-.04,-.004)))
            band='wide'
        row=dict(id=k,spec=spec,band=band,status='overlap');rows.append(row)
        b=fork(s);st.launch_ball(b,**spec)
        if any(b.ball_geom in c.geom for c in b.data.contact):continue
        m=Monitor(b);pre=[]
        with patch.object(mujoco,'mj_step',m):
            for j in range(25):
                a=carry(b,target(j));pre.append(a);st.step_legal(b,a)
                if m.free>=10 or m.ground or m.invalid or (j>=2 and not m.hit):break
        row['status']='miss' if not m.hit else 'invalid' if m.invalid or m.ground else 'no_trigger'
        if m.hit and not m.invalid and not m.ground and m.free>=10:
            e,v,h,u,g=kin(b)
            row['rank']=float(np.linalg.norm(e-[0,.034,-.025])+.09*np.linalg.norm(v-[0,.21,-.68])+.04*np.linalg.norm(h-[0,.13,0])+.018*(1-abs(u[2])))
            ok,actions,post=rescue(fork(b),lambda x,j:demo[j] if j<len(demo) else hold_action(1))
            row['status']='caught' if ok else 'failed'
            np.savez_compressed(p/f'{k}.npz',pre=pre,contacts=m.rows,actions=actions,post=post.rows,q=b.data.qpos)
            if ok:
                np.savez_compressed(out/'transfer'/f'{i}_{k}.npz',actions=actions,post=post.rows)
        if k%16==15:(p/'cases.json').write_text(json.dumps(rows))
    (p/'cases.json').write_text(json.dumps(rows))
    return i,Counter(r['status'] for r in rows)

if __name__=='__main__':
    root,out=map(Path,sys.argv[1:3]);n=int(sys.argv[3])
    out.mkdir();(out/'transfer').mkdir()
    cfg=json.loads((root/'plan.json').read_text());cfg.update(n=n,training_only=True,perturb_seed=4711)
    (out/'plan.json').write_text(json.dumps(cfg))
    groups=[9]+[i for i in range(cfg['groups']) if i%4 and i!=9]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for result in pool.imap_unordered(generate_more,[(root,out,i,n) for i in groups]):print(result,flush=True)
