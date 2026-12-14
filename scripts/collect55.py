"""Branch from actual direct52 actions. Never supervise the failed prefix."""
from expand_samples53 import *
from direct52 import load_direct,rollout,read,save,torch
from functools import lru_cache

@lru_cache(None)
def predictor(root):
    torch.set_num_threads(1)
    return load_direct(root/'direct52/direct.pt')

def candidates(old,expert,n,rng):
    err=(old[:n,:3]-expert[:n,:3]).sum(0)
    for i in range(48):
        a=expert.copy();a[:n]=old[:n]
        if i:
            d=int(rng.integers(1,5))
            delta=-err*rng.uniform(.3,1.6)/d+rng.normal(0,[.045,.045,.06])
            a[n:n+d,:3]=np.clip(a[n:n+d,:3]+delta,-1,1)
            if i%4==0:a[n,6]*=-1
        yield a

def correct(s,old,post,expert,rng):
    for n in (2,1):
        if min(len(old),len(expert))<=n:continue
        for i,a in enumerate(candidates(old,expert,n,rng)):
            if preview(s,a)=='ground':continue
            ok,acts,m=rescue(fork(s),policy(a))
            if ok and len(acts)>n and not np.allclose(acts[n],old[n]):
                return dict(actions=np.asarray(acts),post=np.asarray(m.rows),skip=n,
                            failed_actions=old,failed_post=post,attempt=i+1)
    return None

def group(job):
    root,src,g,files=job;p=root/src/'train'/g
    assert int(g) not in read(root/src/'plan.json')['test_groups']
    rows=read(p/'cases.json');out=root/'policy55';records=[]
    for f in files:
        k=int(f.stem.split('_')[1]);r=rows[k];key=src+'_'+f.stem
        done=out/'records'/(key+'.json')
        if done.exists():records.append(read(done));continue
        with np.load(f) as z:expert=z['actions'];post=z['post'];validate(post)
        path=out/'original'/(key+'.npz')
        metrics,_=rollout(st.base,p,r,predictor(root),opening=10,record_path=path)
        initial=restore(p,r)
        rec=dict(key=key,grams=round(1000*r['spec'].get('ball_mass_kg',.05)),skip=0,**metrics)
        with recovery_opening(10):
            if src=='policy55':
                emit(p,r,dict(actions=expert,post=post,skip=0),out/'samples'/(key+'_base.npz'))
            if metrics['ground']:
                with np.load(path) as z:
                    fixed=correct(initial,z['actions'],z['post'],expert,np.random.default_rng([55,int(g),k]))
                if fixed:
                    rec['skip']=fixed['skip']
                    emit(p,r,fixed,out/'samples'/(key+'_fix.npz'))
        save(done,rec);records.append(rec)
    return g,len(records),sum(bool(r['skip']) for r in records)

if __name__=='__main__':
    root=Path(sys.argv[1]);src=sys.argv[2];out=root/'policy55'
    for name in ('records','samples','original'):(out/name).mkdir(exist_ok=True)
    groups={}
    for f in sorted((root/src/'solutions').glob('*.npz')):groups.setdefault(f.stem.split('_')[0],[]).append(f)
    assert groups
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(group,[(root,src,g,files) for g,files in groups.items()]):print(row,flush=True)
