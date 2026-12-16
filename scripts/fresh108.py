"""One model, a fresh physical grasp, randomized arm and wrist motion per draw."""
import sys,os,secrets,time,hashlib
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(Path(__file__).resolve().parent.parent/'joint105'),
              str(Path(__file__).resolve().parent.parent/'check104'),str(Path(__file__).resolve().parent.parent/'stable103')]
import numpy as np
import evaluate105 as sim
from evaluate_active_catch import st,mp,fork,rollout,score,fast_contact,save_npz,recovery_opening
from collect_random_positions import pose,carry
from search_corrective_grasps import proposals,trial
from grasp_outcome import record_outcome
from pack_position_data import write,digest
from transport_path import path_for

def draw(rng):
    cfg=dict(phase=rng.uniform(0,2*np.pi),omega=float(rng.uniform(.5,1.05)*rng.choice([-1,1])),
        tilt=rng.uniform(-1.15,1.15),first=-int(rng.integers(210,421)),
        center=rng.uniform([.44,-.04,.55],[.49,.04,.64]),radii=rng.uniform([.09,.18,.055],[.15,.27,.105]),
        yaw=rng.uniform(-.8,.8),vertical_ratio=rng.uniform(.7,1.6))
    wrist=rng.uniform([-.14,-.14,-.65],[.14,.14,.65])
    spec=dict(approach='azimuth',heading_rad=rng.uniform(-np.pi,np.pi),elevation_rad=rng.uniform(-.55,.30),
              speed=rng.uniform(7.,16.),offset=rng.uniform(-.031,.031),z_off=rng.uniform(-.05,.01),ball_mass_kg=.08)
    return cfg,wrist,spec

def transport(seed,archive_ticks=()):
    rng=np.random.default_rng(seed)
    cfg,wrist,spec=draw(rng)
    s=st.prepare(st.plan(seed,1)[0])
    if s is None:return 'grasp'
    h=s.ids.hand_body
    cfg['origin']=s.data.xpos[h].copy()
    first,path=path_for(cfg)
    snaps={};clock=first*10;pre=[];ct=[];hit=None;release=None
    def before(b):
        nonlocal clock
        clock+=1
        if clock>=-70 or clock in archive_ticks:snaps[clock]=fork(b),u.copy()
        row=fast_contact(b)
        if not row[3] or row[1]:raise Dropped()
    try:
        for j in range(first,0):
            u=carry(s,path(j))
            # Smoothly accumulate a sampled wrist rotation over the first 2 s.
            k=j-first
            if k<100:u[3:6]=wrist*(1-np.cos(2*np.pi*(k+.5)/100))/(100*.02*4)
            st.step_legal(s,u,after_substep=before)
            pre.append(u.copy())
    except Dropped:return 'transport'
    assert clock==0
    st.launch_ball(s,**spec)
    assert abs(s.model.body_mass[s.ball_body]-.08)<1e-12
    if any(s.ball_geom in c.geom for c in s.data.contact):return 'overlap'
    def observe(b):
        nonlocal clock,hit,release
        if release is not None:return
        clock+=1
        row=fast_contact(b);ct.append(row)
        if row[1] or (hit is None and not row[2] and not row[3]):raise Dropped()
        snaps[clock]=fork(b),u.copy()
        if row[2] and hit is None:
            xyz,v=pose(b)
            hit=dict(tick=clock,xyz=xyz.tolist(),velocity=v.tolist(),
                     joints=b.data.qpos[b.model.jnt_qposadr[b.ids.arm_jnt]].tolist(),
                     rotation=b.data.xmat[h].copy().tolist())
        if hit and not row[0] and clock>hit['tick']:release=clock
    approach=[]
    try:
        for j in range(25):
            u=carry(s,path(j));approach.append(u.copy())
            st.step_legal(s,u,after_substep=observe)
            if release is not None:break
            if hit is None and j>=2:return 'miss'
    except Dropped:return 'lost_before_valid_release'
    if release is None:return 'no_release'
    if np.linalg.norm(hit['velocity'])<.012:return 'stationary'
    assert (np.array(pre)[:,6]>.999).all() and (np.array(approach)[:,6]>.999).all()
    meta=dict(seed=seed,wrist=wrist.tolist(),hit=hit,strike=spec,release=release)
    arrays=dict(pre=pre,approach=approach,contacts=np.array(ct))
    return {j:snaps[j] for j in [*range(release-70,release+1,10),*archive_ticks]},arrays,meta

class Dropped(Exception):pass

def result(start,a,p,ct,t,arrays,prefix):
    stat=score(start,a,p,ct,t)
    values={k:stat[k] for k in ('caught','active','ms')}
    values['stable']=False
    arrays[prefix+'actions']=a;arrays[prefix+'post']=p
    if stat['caught']:
        rec=record_outcome(fork(start),a,p,fast_contact)
        c=rec['outcome_contacts']
        assert c.shape==(501,4)
        arrays[prefix+'hold']=c
        values['stable']=bool(stat['active'] and c[:,3].all() and not c[:,1].any())
    return values

def case(job,*,run_model=None,check_expert=None,extra_trial=None):
    folder,i,entropy=job
    rejected=[]
    for k in range(60):
        seed=int(np.random.SeedSequence([entropy,i,k]).generate_state(1,dtype=np.uint64)[0])
        r=transport(seed)
        if not isinstance(r,str):break
        rejected.append(r)
    else:raise RuntimeError('No valid physical impact within 60 new draws')
    snaps,arr,meta=r
    t=meta['release'];start,prev=snaps[t];ct=arr['contacts']
    meta.update(index=i,rejected=rejected)
    if run_model is None:
        a,p=sim.run(snaps,t)
        ac,pc=rollout(start,lambda b,j:a[j])
        np.testing.assert_array_equal(a,ac);np.testing.assert_array_equal(p,pc)
        meta['model']=result(start,a,p,ct,t,arr,'model_')
    else:
        meta['model']=run_model(snaps,t,arr)
    # Independent feasibility check. No model outputs are used to search.
    meta['eligible']=False
    experts=[trial] if extra_trial is None else [trial,extra_trial]
    choices=((fn,p) for fn in experts for p in proposals(seed,False))
    for n,(expert,params) in enumerate(choices,1):
        with recovery_opening(10):candidate=expert(start,prev,params,observe=fast_contact)
        if candidate is None:continue
        u,c=rollout(start,lambda b,j:candidate[j],len(candidate))
        data={}
        if result(start,u,c,ct,t,data,'expert_')['stable'] and (check_expert is None or check_expert(start,u,c)):
            arr.update(data);meta['eligible']=True
            break
    meta['attempts']=n
    meta['state_sha']=hashlib.sha256(np.r_[start.data.qpos,start.data.qvel].tobytes()).hexdigest()
    save_npz(folder/f'{i}.npz',**arr)
    write(folder/f'{i}.json',meta)
    return meta

def summarize(rows):
    if len({r['state_sha'] for r in rows})!=len(rows):raise ValueError('duplicate physical state')
    if len({r['seed'] for r in rows})!=len(rows):raise ValueError('duplicate seed')
    n=sum(r['eligible'] for r in rows)
    wins=sum(r['eligible'] and r['model']['stable'] for r in rows)
    return dict(n=len(rows),eligible=n,won=wins,failed=n-wins,unscored=len(rows)-n,
                rate=wins/n if n else None,other_success=sum(not r['eligible'] and r['model']['stable'] for r in rows))

def main(root,model,count,*,worker=case,setup=sim.setup,workers=10):
    if count<1:raise ValueError('positive count required')
    entropy=secrets.randbits(128)
    folder=root/f'{entropy:032x}'
    folder.mkdir(parents=True,exist_ok=False)
    sha=digest(model)
    print('id',folder.name,flush=True)
    write(folder/'plan.json',dict(run=folder.name,model=sha,count=count))
    start=time.time();rows=[]
    with mp.Pool(workers,setup,(mp.Lock(),model)) as pool:
        for row in pool.imap(worker,[(folder,i,entropy) for i in range(count)]):
            rows.append(row)
            if len(rows)%16==0:print(len(rows),round(time.time()-start,1),flush=True)
    assert sha==digest(model) and len(rows)==count
    summary=summarize(rows)
    write(folder/'results.json',dict(run=folder.name,model=sha,summary=summary,rows=rows))
    print(summary,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
