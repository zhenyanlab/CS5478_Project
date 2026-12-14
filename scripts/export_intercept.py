"""Reproduce a searched demonstration, with real camera history and paired controls."""
from moving_dataset import *
from impact_retry import CylinderFusionHistory,SPHERE_CAMERA
from post_loss import recovery_opening
from transport_path import path_for

def export(root,solution,out,allow_ground=False,split='train',live=None):
    group,k=map(int,solution.stem.split('_'))
    assert group%4
    p=root/split/str(group);out.mkdir()
    seed=json.loads((root/'plan.json').read_text())['seed']
    case=json.loads((p/'cases.json').read_text())[k]
    spec=case['spec']
    with np.load(solution) as f:
        demo=f['actions'];expected=f['post']
        opening=float(f['opening']) if 'opening' in f else st.TAU_OPEN
    with np.load(p/f'{k}.npz') as f:pre=f['pre'];q=f['q']
    with np.load(p/'start.npz') as f:first,target=path_for(f)
    if not hasattr(st,'base'):st.base=st.make_cylinder_sim()[0]
    s=st.prepare(st.plan(seed+group,1)[0])
    d=s.data;states=[];physics=[];frames=[];samples=[]
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA);prev=hold_action(1)
    original=mujoco.mj_step
    def watch(*args,**kw):
        assert not d.xfrc_applied[s.ids.object_body].any()
        original(*args,**kw);c=st.contacts(s)
        physics.append((d.time,c['robot_contacts'],c['ground_contacts'],st.pad_bilateral(s)['bilateral'],c['ball_contacts'],*d.xpos[s.ids.hand_body],d.xpos[s.ids.object_body,2]))
        states.append(d.qpos.copy())
    def tick(stage,a,record=False):
        nonlocal prev
        # Match the evaluation sensor's ten warm-up ticks and initial previous action.
        begin=-first-(10 if split=='test' else 15)
        if len(frames)>=begin:
            sensor.capture(s,hold_action(1) if split=='test' and len(frames)==begin else prev)
        if record:
            f=sensor.features(record=False)
            if live is not None:
                a=hold_action(1)
                a[[0,1,2,6]]=live(f)
            samples.append((f['images'],f['proprio'],a[[0,1,2,6]]))
        with patch.object(mujoco,'mj_step',watch):st.step_legal(s,a)
        frames.append((d.qpos.copy(),stage,int(stage!='Carry'),a.copy()))
        prev=a
    for j in range(first,0):tick('Carry',carry(s,target(j)))
    b=fork(s);m=Monitor(b)
    with patch.object(mujoco,'mj_step',m):
        for j in range(600):st.drive(b,target(j))
    assert not m.invalid and not m.ground
    start=len(frames);st.launch_ball(s,**spec)
    for a in pre:tick('Impact',a)
    np.testing.assert_allclose(d.qpos,q,rtol=0,atol=1e-8)
    trigger=len(frames)
    with recovery_opening(opening):
        if live is None:
            for a in demo:tick('Intercept',a,True)
        else:
            for _ in range(61):
                tick('Intercept',None,True)
                if any(row[2] for row in physics[-10:]):raise RuntimeError('live recovery landed')
                if all(row[3] for row in physics[-50:]):break
            else:raise RuntimeError('live recovery failed')
    anchor=d.xpos[s.ids.hand_body].copy()
    for _ in range(600 if live is not None else len(expected)//10-len(demo)):tick('Hold',carry(s,anchor))
    sensor.close()
    trace=np.asarray(physics);t=trigger*10
    if live is None:np.testing.assert_array_equal(trace[t:,[1,2,4,3]],expected)
    hit=int(np.flatnonzero(trace[:,4])[0])
    free=int(np.flatnonzero(np.convolve((trace[:,1]==0).astype(int),np.ones(10),'valid')==10)[0])
    caught=len(trace)-int(np.argmax(trace[::-1,3]==0))
    assert hit<free<=t-10<caught and trace[start*10-250:hit,3].all()
    landed=bool(trace[:,2].any())
    if landed:
        assert allow_ground
        caught=len(trace)
    else:assert len(trace)-caught>=6000
    assert all(a[6]>.999 for _,_,_,a in frames[:trigger])
    speed=np.linalg.norm(np.diff(trace[hit-251:hit,5:8],axis=0),axis=1)/.002
    assert speed.min()>.02
    assert trace[:hit,3].all()
    report=dict(group=group,id=k,hit=hit,free=free,trigger=t,caught=caught,hold_ms=2*(len(trace)-caught),
        min_center_m=float(trace[:,8].min()),catch_center_m=None if landed else float(trace[caught,8]),speed=float(speed[-1]),
        no_ball_bilateral_steps=len(m.rows),examples=len(samples),ground=landed,post_loss_opening=opening)
    if 'after' in case:report.update(before=case['before'],after=case['after'])
    report['span_m']=np.ptp(trace[:start*10,5:8],axis=0).tolist()
    np.save(out/'states.npy',states);np.save(out/'physics.npy',trace)
    np.savez_compressed(out/'trace.npz',**dict(zip(['q','stage','round','action'],map(np.asarray,zip(*frames)))))
    np.savez_compressed(out/('failure.npz' if landed else 'expert.npz'),post_loss_opening=opening,**dict(zip(['images','proprio','y'],map(np.stack,zip(*samples)))))
    (out/'events.json').write_text(json.dumps([dict(frame=start,trigger=trigger,end=len(frames),hit=True,free=True,ground=landed,held=not landed,**spec)]))
    (out/'solver.json').write_text(json.dumps(dict(stationary=False,expert=report)))
    print(report)
if __name__=='__main__':export(*map(Path,sys.argv[1:4]))
