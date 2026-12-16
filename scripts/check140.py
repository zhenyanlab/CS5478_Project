"""One audited correction per training release; native causal windows are a derived cache."""
from collect140 import (ROOT,OUT,LOG,WEIGHT,REF,select,g,np,st,e,runner,restore,sha,read,xy,Image,
    enc,sys,csv,io,hashlib,zipfile,time,json,free_intervals,shutil)
import mujoco

def init(lock):
    global net
    from train123 import NativePolicy
    lib,=list((ROOT/'outputs').glob('*/work/avlib'))
    enc.init(lock,str(lib.resolve()))
    runner.setup(lock,WEIGHT)
    net=NativePolicy().eval()
    net.load_state_dict(e.sim.model.model.state_dict(),strict=True)

def verify_policy_inputs(d):
    import torch
    j=int(d['takeover'])
    assert d['prefix_low'].shape==(8+j,64,64,3)
    assert d['prefix_tile'].shape==(8+j,96,96,3)
    def tensor(x):return torch.from_numpy(x).permute(0,3,1,2).float()/255.
    with torch.inference_mode():
        marks,crops=net.frames(tensor(d['prefix_low']),tensor(d['prefix_tile']))
        robot=torch.from_numpy(d['prefix_state'])
        for k in range(j):
            ix=slice(k,k+8)
            move,jaw,_=net.decide(marks[ix][None],crops[ix][None],robot[ix][None],torch.tensor([k]))
            a=np.r_[move[0].numpy(),1. if float(jaw[0])>=0 else -1.]
            np.testing.assert_allclose(a,d['cmd'][k],rtol=0,atol=3e-5)

def table(blob):
    return list(csv.reader(io.StringIO(blob.decode('utf-8-sig'))))[1:]

def verify_tables(d,assets):
    frames=table(assets[1])
    cmds=table(assets[2])
    a=np.array([r[4:] for r in cmds],float)
    times=np.array([int(r[2]) for r in cmds])
    # Source archives include a closed-grip counterfactual tail. Playback
    # switches to the policy precisely at release, including mid-command.
    approach=d['ap'][:(int(d['t'])+9)//10]
    offset=len(d['warm'])+len(approach)
    n=len(d['cmd']);j=int(d['takeover'])
    assert len(a)==offset+n+50 and 0<j<n
    np.testing.assert_array_equal(times[offset:],20*np.arange(n+50))
    np.testing.assert_array_equal(a,np.vstack([d['warm'],approach,d['cmd'],d['outcome_actions']]))
    assert [r[3] for r in cmds[offset:offset+n]]==['模型追抓']*j+['专家纠偏']*(n-j)
    for r in frames:
        ms=int(r[2]);k=times.searchsorted(ms)-1
        assert int(r[4])==k+1 and int(r[5])==int(cmds[k][1])
        assert int(r[1])-int(r[5])==ms-times[k] and 0<ms-times[k]<=20
        assert r[-1]==(str(k+2) if k+1<len(times) and times[k+1]==ms else '')
        np.testing.assert_array_equal(np.array(r[7:14],float),a[k])
    assert int(frames[-1][2])==int(d['outcome_ms'][0])+1000
    return a[offset:offset+n+10].astype('f')

def cache(ident,d,cmd):
    snaps,t,arr,state=restore(ROOT,ident)
    assert state==str(d['state_sha'])
    start=snaps[t][0]
    b=g.fork(start)
    m=b.model;ids=b.ids
    pads=np.flatnonzero(np.isin(m.geom_bodyid,[ids.left_body,ids.right_body]) &
              (m.geom_contype!=0)&(m.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
    tmp=mujoco.MjData(m);contacts=[];gaps=[]
    def observe(s):
        c=g.fast_contact(s);gap=0.
        if not c[0] and not c[1]:
            tmp.qpos[:]=s.data.qpos;mujoco.mj_kinematics(m,tmp)
            gap=max(0.,1000*min(mujoco.mj_geomDistance(m,tmp,int(i),ids.object_geom,1.,None) for i in pads))
        contacts.append(c);gaps.append(gap)
    sensor=e.sim.Sensor(camera=e.sim.FULL_ARM_CAMERA)
    sensor.renderer=e.sim.collector._renderer
    low=[];tile=[];obs=[]
    def capture(s,u):
        sample=g.fork(s);mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,u);e.sim.collector._renderer=sensor.renderer
        frame=sensor.frames[-1];x=sensor.proprio[-1]
        assert frame.shape==(1024,1024,3) and x.shape==(54,)
        cx,cy=xy(x[None])[0]
        tile.append(frame[cy-48:cy+48,cx-48:cx+48].copy())
        low.append(np.asarray(Image.fromarray(frame).reduce(16)))
        obs.append(x.copy())
    for k in range(t-70,t,10):capture(*snaps[k])
    n=len(d['cmd']);j=int(d['takeover'])
    observe(b)
    with g.recovery_opening(10):
        for k,u in enumerate(cmd):
            if k<n:np.testing.assert_array_equal(d['chase'][k],b.data.qpos)
            capture(b,cmd[k-1] if k else snaps[t][1])
            assert abs(sensor.times[-1]-start.data.time-.02*k)<1.e-8
            st.step_legal(b,u,after_substep=observe)
    event=len(d['post'])
    np.testing.assert_array_equal(contacts[1:event+1],d['post'])
    np.testing.assert_array_equal(contacts[event:],d['outcome_contacts'][:len(contacts)-event])
    intervals=free_intervals(np.array(contacts[:event+1]),gaps)
    if not any(ms>=20 and gap>=1 for _,ms,gap in intervals):return None
    obs=np.array(obs,dtype='f')
    np.testing.assert_array_equal(obs[:j+8],d['prefix_state'])
    # Use exactly the pixels observed by the acting policy through takeover.
    # New frames after that point come from the corrected physical branch.
    low[:j+8]=d['prefix_low']
    tile[:j+8]=d['prefix_tile']
    verify_policy_inputs(d)
    np.testing.assert_allclose(obs[8:,27:34],cmd[:-1],atol=1e-6)
    return dict(obs=obs,low=np.array(low),tile=np.array(tile),u=cmd,n=n,begin=j,ident=ident,state=state)

def check(row):
    ident=row['id'];path=OUT/'audit'/f'{ident}.json'
    native=OUT/'native'/f'{ident}.npz';clip=OUT/'clips'/f'{ident}.zip'
    if path.exists():
        record=read(path)
        if record['ok']:assert record['native']==sha(native) and record['zip']==sha(clip)
        return record
    if shutil.disk_usage(OUT).free<12*1024**3:raise RuntimeError('disk')
    f=OUT/'raw'/f'{ident}.npz'
    assert row['raw_sha']==sha(f) and row['accepted'] and row['model']==REF
    with np.load(f) as z:d=dict(z)
    assert row['state']==str(d['state_sha']) and row['takeover']==int(d['takeover'])
    np.testing.assert_array_equal(d['cmd'][:row['takeover']],row['commands'][:row['takeover']])
    info,assets=enc.make(d,ident-109000000,True)
    u=verify_tables(d,assets)
    window=cache(ident,d,u)
    if window is None:
        result=dict(id=ident,ok=False,reason='separate_intervals')
        g.write(path,result)
        return result
    with native.with_suffix('.tmp').open('wb') as fp:np.savez_compressed(fp,**window)
    native.with_suffix('.tmp').replace(native)
    with zipfile.ZipFile(clip.with_suffix('.tmp'),'w') as z:
        for key,blob in zip(info[20:23],assets,strict=True):z.writestr(key,blob)
    with zipfile.ZipFile(clip.with_suffix('.tmp')) as z:
        assert z.testzip() is None and len(z.namelist())==3
        reopened=[z.read(key) for key in info[20:23]]
        assert reopened==assets
        np.testing.assert_array_equal(u,verify_tables(d,reopened))
    clip.with_suffix('.tmp').replace(clip)
    result=dict(id=ident,ok=True,state=row['state'],begin=row['takeover'],steps=row['steps'],ms=row['catch_ms'],
                video=info[24],zip=sha(clip),native=sha(native),frames=info[3],replayed=True)
    g.write(path,result)
    return result

def run(limit,count):
    assert sha(WEIGHT)==REF
    ids=select()[:limit]
    rows=[];tm=time.monotonic()
    for i in ids:
        r=read(OUT/'attempts'/f'{i}.json')
        assert r['id']==i
        if r['accepted']:rows.append(r)
    results=[]
    with g.mp.Pool(count,init,(g.mp.Lock(),)) as pool:
        for x in pool.imap(check,rows):
            results.append(x)
            if len(results)%25==0 or len(results)==len(rows):print('checked',len(results),len(rows),round(time.monotonic()-tm,1),flush=True)
    keep=[r for r in results if r['ok']]
    for key in ['id','state','video']:
        assert len(keep)==len(set(r[key] for r in keep))
    g.write(LOG/f'audit-{limit}.json',results)
    print('verified',len(keep),'rejected',len(rows)-len(keep))

if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
