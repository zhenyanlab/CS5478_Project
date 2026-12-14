"""Refine the best near catches, including the timing of braking."""
from moving_dataset import *
from impact_intercept import restore

def refine(job):
    root,key=job
    group,k=key.split('_');p=root/'train'/group
    s=restore(p,json.loads((p/'cases.json').read_text())[int(k)])
    initial=np.array(json.loads((root/'search'/(key+'.json')).read_text())['x'])
    rng=np.random.default_rng([472,int(group),int(k)])
    dest=root/'refine'/key
    elite=[];mu=initial.copy();scale=np.array([.55,.65,1.35,.08,.08,.16,.19,.19,.45])
    for i in range(400):
        x=(initial if i%3==0 else mu)+rng.normal(size=9)*scale*(1 if i%2 else .38)
        close,change,stop=np.rint(x[:3]).astype(int)
        b=fork(s);acts=[];bil=peak=0;best=1e6
        for j in range(23):
            vel=x[3:6] if j<change else x[6:9] if j<change+stop else np.zeros(3)
            a=st._action_from(b,vel,np.zeros(3),st.TAU_OPEN if j<close else st.TAU_SECURE)
            acts.append(a);st.step_legal(b,a)
            if st.contacts(b)['ground_contacts']:break
            bil=bil+1 if st.pad_bilateral(b)['bilateral'] else 0
            peak=max(peak,bil)
            d=b.data;e=d.xpos[b.ids.object_body]-d.xpos[b.ids.hand_body]-.103*d.xmat[b.ids.hand_body].reshape(3,3)[:,2]
            if j>=close:best=min(best,np.linalg.norm(e)-.022*bil-.45*np.mean(d.qpos[b.ids.finger_jnt]))
            if bil>=8:break
        if peak>=8:
            ok,actions,m=rescue(fork(s),lambda b,j:acts[j] if j<len(acts) else hold_action(1))
            if ok:
                np.savez_compressed(dest.with_suffix('.npz'),actions=actions,post=m.rows)
                dest.with_suffix('.json').write_text(json.dumps(dict(success=True,attempt=i+1,x=x.tolist())))
                return key,True,i+1
        elite.append((best,x));elite.sort(key=lambda pair:pair[0]);elite=elite[:8]
        if i%16==15:
            mu=np.mean([v for _,v in elite],axis=0)
            dest.with_suffix('.json').write_text(json.dumps(dict(success=False,attempt=i+1,score=elite[0][0])))
    return key,False,elite[0][0]

if __name__=='__main__':
    root=Path(sys.argv[1]);(root/'refine').mkdir()
    files=sorted((root/'search').glob('*.json'),key=lambda f:json.loads(f.read_text()).get('score',1))
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for result in pool.imap_unordered(refine,[(root,f.stem) for f in files[:12]]):print(result,flush=True)
