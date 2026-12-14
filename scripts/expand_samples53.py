"""Export verified demonstrations and paired post-loss corrections for training."""
from moving_dataset import *
from train_moving import rebuild
from impact_intercept import restore
from impact_retry import CylinderFusionHistory,SPHERE_CAMERA
from post_loss import recovery_opening

def policy(seq):
    return lambda b,j:seq[j].copy() if j<len(seq) else hold_action(1)

def preview(s,seq):
    b=fork(s);bil=0
    for j in range(23):
        st.step_legal(b,policy(seq)(b,j))
        if st.contacts(b)['ground_contacts']:return 'ground'
        bil=bil+1 if st.pad_bilateral(b)['bilateral'] else 0
        if bil>=6:return 'contact'
    return 'unknown'

def repair(s,original,rng):
    # Perturb only the first two post-trigger translation commands. Never teach these errors.
    for magnitude in (.16,.10,.065,.04):
        direction=rng.normal(size=3);direction/=np.linalg.norm(direction);direction[2]*=.3
        wrong=original.copy();wrong[:2,:3]=np.clip(wrong[:2,:3]+magnitude*direction,-1,1)
        err=(wrong[:2,:3]-original[:2,:3]).sum(0)
        if np.linalg.norm(err)<.025 or preview(s,wrong)!='ground':continue
        ok,failed,control=rescue(fork(s),policy(wrong))
        if ok or not control.ground:continue
        for j in range(32):
            fixed=wrong.copy();duration=int(rng.integers(1,5))
            delta=-err*rng.uniform(.65,1.65)/duration
            delta+=rng.normal(0,[.025,.025,.009])
            fixed[2:2+duration,:3]=np.clip(fixed[2:2+duration,:3]+delta,-1,1)
            if preview(s,fixed)!='contact':continue
            ok,actions,m=rescue(fork(s),policy(fixed))
            if ok:
                return dict(actions=np.asarray(actions),post=np.asarray(m.rows),failed_actions=np.asarray(failed),
                            failed_post=np.asarray(control.rows),skip=2)
    return None

def validate(post):
    assert len(post)>=6000 and not post[:,1].any() and post[-6000:,3].all()

def emit(p,r,record,dest):
    initial,warm=rebuild(p);s=fork(initial)
    with np.load(p/f"{r['id']}.npz") as z:pre,q,c=z['pre'],z['q'],z['contacts']
    assert c[:,2].any() and not c[:,1].any() and c[:np.argmax(c[:,2]),3].all()
    assert not c[-10:,:2].any() and np.allclose(pre[:,6],1)
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA);prev=hold_action(1);samples=[]
    try:
        for seq in (warm,pre):
            if seq is pre:st.launch_ball(s,**r['spec'])
            for a in seq:
                sensor.capture(s,prev);st.step_legal(s,a);prev=a
        np.testing.assert_allclose(s.data.qpos,q,rtol=0,atol=1e-8)
        def replay(b,j):
            nonlocal prev
            sensor.capture(b,prev);prev=record['actions'][j].copy()
            if j>=record['skip']:
                f=sensor.features(record=False)
                samples.append((f['images'],f['proprio'],prev[[0,1,2,6]]))
            return prev.copy()
        ok,acts,m=rescue(s,replay)
        assert ok and len(acts)==len(record['actions'])
        np.testing.assert_array_equal(m.rows,record['post'])
        validate(np.asarray(m.rows))
    finally:sensor.close()
    tmp=dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**record,**dict(zip(['images','proprio','y'],map(np.stack,zip(*samples)))))
    tmp.replace(dest)

def process(job):
    root,source,solution,group,base=job
    p=root/source/'train'/group
    assert int(group) not in json.loads((p.parents[1]/'plan.json').read_text()).get('test_groups',[])
    rows=json.loads((p/'cases.json').read_text());report=[]
    dest=root/'expanded53'/'samples'
    for f in sorted((root/solution).glob(group+'_*.npz')):
        k=int(f.stem.split('_')[1]);r=rows[k];key=source+'_'+f.stem
        with np.load(f) as z:
            original=z['actions'];post=z['post']
            assert float(z['opening'])==10
        validate(post)
        initial=restore(p,r)
        with recovery_opening(10):
            if base and not (dest/(key+'.npz')).exists():
                emit(p,r,dict(actions=original,post=post,skip=0),dest/(key+'.npz'))
            path=dest/(key+'_repair.npz')
            if not path.exists():
                result=repair(initial,original,np.random.default_rng([53,int(group),k]))
                if result is not None:emit(p,r,result,path)
        report.append(dict(key=key,source=source,group=int(group),id=k,base=base,repair=path.exists(),
                           grams=round(1000*r['spec'].get('ball_mass_kg',.05))))
    return report

if __name__=='__main__':
    root=Path(sys.argv[1]);mode=sys.argv[2];out=root/'expanded53';(out/'samples').mkdir(parents=True,exist_ok=True)
    sources=[('more47','brake48/10'),('wide49','wide49/solutions'),('heavy51','heavy51/search'),('fresh52','fresh52/solutions')] if mode=='old' else [('heavy53','heavy53/solutions')]
    jobs=[]
    for source,solution in sources:
        groups=sorted({f.stem.split('_')[0] for f in (root/solution).glob('*_*.npz')})
        jobs.extend((root,source,solution,g,mode!='old') for g in groups)
    assert jobs
    reports=[]
    with mp.Pool(int(sys.argv[3]),st.init,(mp.Lock(),)) as pool:
        for rows in pool.imap_unordered(process,jobs):
            reports.extend(rows);print(rows[0]['source'],rows[0]['group'],len(rows),sum(r['repair'] for r in rows),flush=True)
            (out/(mode+'.partial.json')).write_text(json.dumps(reports))
    (out/(mode+'.json')).write_text(json.dumps(reports,indent=2))
