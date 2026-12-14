"""Three velocity phases, then hold. Search on training groups other than 9."""
from moving_dataset import *
from impact_intercept import restore,kin
from post_loss import recovery_opening

def attempt(s,x):
    b=fork(s);acts=[];best=1e6;bil=0;peak=0
    close,turn,brake,stop=np.rint(x[:4]).astype(int)
    for j in range(23):
        vel=x[4:7] if j<turn else x[7:10] if j<brake else x[10:13] if j<stop else np.zeros(3)
        a=st._action_from(b,vel,np.zeros(3),st.TAU_OPEN if j<close else st.TAU_SECURE)
        acts.append(a);st.step_legal(b,a)
        if st.contacts(b)['ground_contacts']:break
        bil=bil+1 if st.pad_bilateral(b)['bilateral'] else 0
        peak=max(peak,bil)
        d=b.data;e=d.xpos[b.ids.object_body]-d.xpos[b.ids.hand_body]-.103*d.xmat[b.ids.hand_body].reshape(3,3)[:,2]
        if j>=close:
            score=np.linalg.norm(e)-.03*bil-.45*min(.018,np.mean(d.qpos[b.ids.finger_jnt]))
            best=min(best,score)
        if bil>=7:break
    return best,peak,acts

def solve(job):
    root,out,key,limit,budget,*options=job
    group,k=key.split('_');assert int(group)%4 and group!='9'
    split=options[0] if options else 'train'
    if split=='test' and out.name!='test_diagnostics':raise ValueError('Keep held-out searches isolated')
    p=root/split/group;s=restore(p,json.loads((p/'cases.json').read_text())[int(k)])
    e,v,h,u,g=kin(s)
    search_seed=options[1] if len(options)>1 else 48
    rng=np.random.default_rng([search_seed,int(group),int(k)])
    if limit==2:
        x=np.array(json.loads((root/'search'/(key+'.json')).read_text())['x'])
        mu=np.r_[x[0],x[1],x[1]+x[2],x[1]+x[2]+2,x[3:],0,0,-.35]
        sd=np.array([.65,.65,1,1,.08,.11,.19,.16,.17,.32,.24,.24,.48])
    else:
        mu=np.r_[5,3,6,8,v[:2]+13*e[:2],-2.6,v[:2],-2.2,0,0,-.6]
        sd=np.array([1.4,1,1.5,1.5,.32,.32,.75,.36,.36,.72,.26,.26,.5])
    initial=mu.copy();elite=[];dest=out/key
    with recovery_opening(limit):
        for i in range(budget):
            x=(initial if i%5==0 else mu)+rng.normal(size=13)*sd*(1 if i%2 else .4)
            x[:4]=np.clip(x[:4],1,13)
            score,peak,acts=attempt(s,x)
            if peak>=5:
                ok,actions,m=rescue(fork(s),lambda b,j:acts[j] if j<len(acts) else hold_action(1))
                if ok:
                    np.savez_compressed(dest.with_suffix('.npz'),actions=actions,post=m.rows,opening=limit)
                    dest.with_suffix('.json').write_text(json.dumps(dict(success=True,attempt=i+1,opening=limit,x=x.tolist())))
                    return key,limit,True,i+1
            elite.append((score,x));elite.sort(key=lambda pair:pair[0]);elite=elite[:10]
            if (i+1)%20==0 or i+1==budget:
                mu=np.mean([v for _,v in elite],axis=0)
                dest.with_suffix('.json').write_text(json.dumps(dict(success=False,attempt=i+1,opening=limit,score=elite[0][0],x=elite[0][1].tolist())))
    return key,limit,False,elite[0][0]

if __name__=='__main__':
    root,out=map(Path,sys.argv[1:3]);out.mkdir()
    files=sorted((f for f in (root/'search').glob('*.json') if not f.stem.startswith('9_')),key=lambda f:json.loads(f.read_text())['score'])
    jobs=[(root,out/str(limit),f.stem,limit,int(sys.argv[4])) for f in files[:int(sys.argv[3])] for limit in (2,10)]
    for limit in (2,10):(out/str(limit)).mkdir()
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(solve,jobs):print(row,flush=True)
