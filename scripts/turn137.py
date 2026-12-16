"""Offline physics diagnostic. Never used by the deployed policy."""
from preclose137 import (ROOT,OUT,st,mp,read,digest,cap,simulate,fork,geometry,transport,
                         recovery_opening,e,hashlib,np,json,csv,time)
import mujoco
from controllers.nominal import _integrate_rot
from controllers.recovery.action_map import W_MAX
from controllers.recovery.action_map import normalize_vz,AIRBORNE_V3,hand_translation

PLANS=((0,False),(40,False),(60,False),(40,True),(60,True))

def compensate(hand,desired,old,new):
    dw=hand.T@desired@((new[3:6]-old[3:6])*W_MAX)
    velocity=hand_translation(old,AIRBORNE_V3)-np.cross(dw,[0.,0.,.103])
    out=new.copy()
    out[:2]=np.clip(velocity[:2],-1,1)
    out[2]=normalize_vz(velocity[2])
    return out

def steer(axis,omega,desired,cmd,horizon):
    # Predict cylinder direction by extrapolating angular velocity in world frame.
    # Axis-a and axis+a represent the same cylinder. Only correct the dot product.
    assert horizon>0
    a=_integrate_rot(np.eye(3),omega,horizon)@axis
    original=desired@cmd*W_MAX
    y=_integrate_rot(desired,original,horizon)[:,1]
    cross=np.cross(y,a)
    if np.linalg.norm(cross)<1.e-9:return cmd.copy()
    error=np.arcsin(np.clip(y@a,-1.,1.))
    correction=-error*cross/np.linalg.norm(cross)/(horizon*W_MAX)
    return cap(cmd+desired.T@cap(correction,.25),.55)

def modify(s,a,horizon,adjust):
    result=a.copy()
    if horizon==0 or a[6]>=0:return result
    b=fork(s);mujoco.mj_forward(b.model,b.data)
    obj=b.ids.object_body
    v=np.empty(6)
    mujoco.mj_objectVelocity(b.model,b.data,mujoco.mjtObj.mjOBJ_BODY,obj,v,0)
    axis=b.data.xmat[obj].reshape(3,3)[:,2]
    result[3:6]=steer(axis,v[:3],s.fsm.r_des.reshape(3,3),a[3:6],horizon)
    if adjust:
        result=compensate(b.data.xmat[b.ids.hand_body].reshape(3,3),s.fsm.r_des.reshape(3,3),a,result)
    return result

def replay_turn(s,z,r,horizon,adjust):
    b=fork(s);commands=[];when=[]
    def watch(state):
        if not when:
            c=e.fast_contact(state)
            if c[1] or c[3]:when.append((c[1],geometry(state)))
    with recovery_opening(10):
        for a in z['model_actions']:
            u=modify(b,a,horizon,adjust) if not when else a.copy()
            commands.append(u)
            st.step_legal(b,u,after_substep=watch)
        for a in z['model_extra'][:5]:
            if when:break
            st.step_legal(b,a,after_substep=watch)
    changed=np.array(commands)
    base=z['model_actions']
    cols=[6] if adjust else [0,1,2,6]
    np.testing.assert_array_equal(changed[:,cols],base[:,cols])
    np.testing.assert_array_equal(changed[base[:,6]>0],base[base[:,6]>0])
    result=simulate(s,changed,z,r,ref=horizon==0)
    good=result['category'] in ('stable','ground','interrupted')
    if good:assert when and not when[0][0]
    return dict(**result,angle=when[0][1]['angle'] if good else None,
                radial=when[0][1]['radial_mm'] if good else None,commands=changed.tolist())

def study(job):
    src,r=job
    i=r['index'];t=r['release']
    snaps,arr,meta=transport(r['seed'],range(t-30,t))
    s=snaps[t][0]
    assert meta['release']==t and meta['hit']['tick']==r['hit']['tick']
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==r['state_sha']
    with np.load(src/f'{i}.npz') as data:z=dict(data)
    for name in ('contacts','pre','approach'):np.testing.assert_array_equal(arr[name],z[name])
    return dict(index=i,rows=[replay_turn(s,z,r,ms/1000.,adjust) for ms,adjust in PLANS])

def summarize(cases):
    answer=[]
    for j,(h,adjust) in enumerate(PLANS):
        rows=[x['rows'][j] for x in cases]
        active=[x['rows'] for x in cases if x['rows'][j]['angle'] is not None]
        stable=np.array([x['category']=='stable' for x in rows])
        old=np.array([x['rows'][0]['category']=='stable' for x in cases])
        measures={}
        for key in ('angle','radial'):
            dif=np.array([x[j][key]-x[0][key] for x in active])
            measures[key]=dict(reduced=int((dif<0).sum()),median_change=float(np.median(dif)))
        answer.append(dict(ms=h,adjust=adjust,n=len(rows),active=len(active),stable=int(stable.sum()),
            rescued=int((stable&~old).sum()),lost=int((~stable&old).sum()),**measures))
    return answer

if __name__=='__main__':
    src=read(ROOT/'results.json')
    assert src['model']==digest(ROOT/'catch.pt')
    jobs=[(ROOT/'eval'/src['run'],r) for r in src['rows'] if r['eligible'] and r['model']['active']]
    assert len(jobs)==60
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        cases=[]
        for i,r in enumerate(pool.imap(study,jobs),1):
            cases.append(r)
            if i%10==0:print('checked',i,flush=True)
    summary=summarize(cases)
    (OUT/'turn.json').write_text(json.dumps(dict(source=digest(ROOT/'results.json'),cases=cases,
        summary=summary),indent=2,allow_nan=False),encoding='utf8')
    with (OUT/'turn.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('编号 预测提前量ms 速度补偿 结局 首次事件ms 首次失力间隔ms 接触夹角偏差度 横向偏差mm'.split())
        for case in cases:
            for (ms,adjust),r in zip(PLANS,case['rows']):
                w.writerow([case['index'],ms,adjust,r['category'],r['ms'],r['loss'],r['angle'],r['radial']])
    print(summary)
