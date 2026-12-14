"""Search post-detachment controls on training trajectories only."""
from impact_intercept import restore,kin
from moving_dataset import *
from train_moving import cases
import multiprocessing as mp

def trial(initial,x):
    s=fork(initial);actions=[];best=1e6;bil=0;trace=[]
    e,v,h,u,g=kin(s)
    # Two velocity phases followed by braking and holding.
    close,change,stop=np.rint(x[:3]).astype(int)
    for j in range(17):
        vel=x[3:6] if j<change else x[6:9] if j<change+stop else np.zeros(3)
        a=st._action_from(s,vel,np.zeros(3),st.TAU_OPEN if j<close else st.TAU_SECURE)
        actions.append(a.copy());st.step_legal(s,a)
        if st.contacts(s)['ground_contacts']:break
        e,v,h,u,g=kin(s)
        b=bool(st.pad_bilateral(s)['bilateral'])
        bil=bil+1 if b else 0
        trace.append([*e,*v,*h,g,int(b)])
        if j>=close:
            score=np.linalg.norm(e)+.018*np.linalg.norm(v-h)-.045*min(bil,6)-.35*min(g,.018)
            best=min(best,score)
        if bil>=5:break
    return best,actions,trace

def search(job):
    root,out,group,k,budget,*prior=job
    p=root/'train'/group;r=json.loads((p/'cases.json').read_text())[k]
    assert r['status']=='failed' and int(group)%4
    s=restore(p,r);e,v,h,u,g=kin(s)
    rng=np.random.default_rng([44,int(group),k])
    xy=np.clip(v[:2]+e[:2]*14,-1,1)
    mu=np.r_[7,4,4,xy,-2.5,v[:2],-2.5]
    sd=np.array([1.7,1.7,1.6,.38,.38,.9,.45,.45,1.])
    if prior and prior[0] is not None:
        # Transfer timing, compensate for different lateral drift at separation.
        seed=np.array(prior[0],float)
        delta=v[:2]-[.014,.21]+8*(e[:2]-[.0014,.0344])
        seed[3:5]+=delta
        seed[6:8]+=delta
        mu=.75*seed+.25*mu
        sd=np.array([1.15,1.4,1.3,.29,.28,.62,.36,.36,.65])
    low=[1,1,1,-1,-1,-3.8,-1,-1,-3.8];high=[10,9,9,1,1,1,1,1,1]
    elite=[];dest=out/f'{group}_{k}.json';attempt=0
    for gen in range(budget):
        for x in np.clip(rng.normal(mu,sd,(24,9)),low,high):
            attempt+=1
            score,actions,trace=trial(s,x)
            elite.append((score,x,trace))
            if score<-.14:
                ok,acts,m=rescue(fork(s),lambda b,j:actions[j] if j<len(actions) else hold_action(1))
                if ok:
                    np.savez_compressed(dest.with_suffix('.npz'),actions=acts,post=m.rows)
                    dest.write_text(json.dumps(dict(success=True,attempt=attempt,trace=trace,x=x.tolist())))
                    return group,k,True,attempt
        elite=sorted(elite,key=lambda a:a[0])[:7]
        xs=np.array([a[1] for a in elite]);mu=xs.mean(0);sd=np.maximum(xs.std(0),[.65,.55,.55,.065,.065,.16,.09,.09,.2])
        score,x,trace=elite[0]
        dest.write_text(json.dumps(dict(success=False,attempt=attempt,score=score,trace=trace,x=x.tolist())))
    return group,k,False,score

if __name__=='__main__':
    root,out,rank=map(Path,sys.argv[1:4]);out.mkdir()
    prior=json.loads(Path(sys.argv[6]).read_text())['x'] if len(sys.argv)>6 else None
    jobs=[(root,out,r['group'],r['id'],int(sys.argv[5]),prior) for r in json.loads(rank.read_text())[:int(sys.argv[4])]]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for result in pool.imap_unordered(search,jobs):print(result,flush=True)
