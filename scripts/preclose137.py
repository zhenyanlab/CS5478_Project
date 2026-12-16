"""Offline one-command sensitivity analysis on archived V137 trials. No model selection."""
import json,csv,time,hashlib
from pathlib import Path
from diagnose112 import st,mp,fork,transport,read,digest,geometry,closings,recovery_opening,np
import eval111 as e
from controllers.recovery.action_map import AIRBORNE_V3,hand_translation,normalize_vz
ROOT=Path('results/heavy61_delivery/scratch137')
OUT=Path('output/mt137/preclose')
KEYS=('radial_mm','speed','angle')
MODES=('original',*KEYS)

def values(s):
    d=geometry(s)
    return np.array([d[k] for k in KEYS])

def cap(x,n):
    return x*min(1.,n/max(1.e-12,np.linalg.norm(x)))

def perturb(a,k,v):
    out=a.copy()
    if k<2:
        xyz=hand_translation(a,AIRBORNE_V3)+v
        out[:2]=np.clip(xyz[:2],-1,1)
        out[2]=normalize_vz(xyz[2])
    else:
        out[3:6]=cap(a[3:6]+v,.55)
    assert out[6]==a[6] and abs(out).max()<=1
    return out

def proposals(s,old,wide=False):
    # Simulate one to three complete decisions before the archived close command.
    # Select steps by the corresponding geometry only, never by grasp success.
    def after(a):
        b=fork(s)
        for cmd in a:st.step_legal(b,cmd)
        return values(b)
    def update(k,v):return np.stack([perturb(a,k,v) for a in old])
    with recovery_opening(10):
        original=after(old)
        items=[(old,original)]
        for k in range(3):
            step=(.18 if k<2 else .45) if wide else (.06 if k<2 else .20)
            grad=[]
            for direction in np.eye(3)*step*.1:
                grad.append(after(update(k,direction))[k]-after(update(k,-direction))[k])
            delta=-np.array(grad)*step/max(1e-12,np.linalg.norm(grad))
            variants=[items[0]]
            for scale in (.5,1.):
                alt=update(k,scale*delta)
                variants.append((alt,after(alt)))
            items.append(min(variants,key=lambda pair:pair[1][k]))
    return items

def simulate(s,u,z,r,ref=False):
    # Retain the archived command clock and start the normal position hold at
    # the original handoff. Never change qpos, qvel or the original grip commands.
    original=z['model_actions'];n=len(original)
    seq=np.vstack((u,z['model_extra']))
    cmd,post=e.rollout(s,lambda b,j:seq[j],n+5)
    status=e.score(s,cmd,post,z['contacts'],r['release'])
    b,held,gap=e.replay(s,cmd,post)
    active=bool(status['active'] and gap>=1.)
    if ref:
        np.testing.assert_array_equal(cmd,original)
        np.testing.assert_array_equal(post,z['model_post'])
        assert active and abs(gap-r['model']['gap_mm'])<1.e-6
    if not status['caught']:
        return dict(category='miss',ms=None,loss=None)
    def watch(b):held.append(e.fast_contact(b))
    with recovery_opening(10):
        for a in seq[len(cmd):]:st.step_legal(b,a,after_substep=watch)
    anchor=b.data.xpos[b.ids.hand_body].copy()
    while len(held)<501:st.step_legal(b,e.carry(b,anchor),after_substep=watch)
    c=np.asarray(held[:501])
    ok=(c[:,3]>0)&(c[:,1]==0)
    loss=None if ok.all() else int(2*np.flatnonzero(~ok)[0])
    category='invalid' if not active else 'stable' if ok.all() else 'ground' if c[:,1].any() else 'interrupted'
    if ref:
        np.testing.assert_array_equal(c,z['model_hold'])
        assert loss==r['model']['first_loss_ms'] and (category=='stable')==r['model']['stable']
    return dict(category=category,ms=2*len(post),loss=loss)

def case(job):
    src,r,prior=job
    i=r['index'];t=r['release']
    assert r['model']['active'] and r['eligible'] and r['strike']['ball_mass_kg']==.08
    snaps,arr,meta=transport(r['seed'],range(t-30,t))
    s=snaps[t][0]
    assert meta['release']==t and r['hit']['tick']==meta['hit']['tick']
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==r['state_sha']
    with np.load(src/f'{i}.npz') as data:z=dict(data)
    for name in ('contacts','pre','approach'):np.testing.assert_array_equal(arr[name],z[name])
    a=z['model_actions']
    assert closings(a)==prior['close']
    j=closings(a)[-1]//20-1
    assert j>=0 and a[j,6]<0<a[j+1,6]
    b=fork(s)
    with recovery_opening(10):
        for u in a[:j]:st.step_legal(b,u)
    new=proposals(b,a[j:j+1])
    for offset,v in [(-2,values(b)),(-1,new[0][1])]:
        np.testing.assert_allclose(v,[prior['attempts'][-1][offset][key] for key in KEYS],rtol=1.e-9,atol=1.e-9)
    result=dict(index=i,tick=j,close_ms=(j+1)*20,variants={})
    for name,(cmd,v) in zip(MODES,new):
        u=a.copy();u[j]=cmd[0]
        res=simulate(s,u,z,r,ref=name=='original')
        result['variants'][name]=dict(command=cmd[0].tolist(),measured=v.tolist(),**res)
    start=max(0,j-2)
    b=fork(s)
    with recovery_opening(10):
        for u in a[:start]:st.step_legal(b,u)
    wide=proposals(b,a[start:j+1],True)
    np.testing.assert_array_equal(wide[0][1],new[0][1])
    result['wide']={}
    for name,(cmd,v) in zip(KEYS,wide[1:]):
        u=a.copy();u[start:j+1]=cmd
        res=simulate(s,u,z,r)
        result['wide'][name]=dict(command=cmd.tolist(),measured=v.tolist(),**res)
    return result

def main():
    source=read(ROOT/'results.json');audit=read(ROOT/'audit/replay.json')
    assert audit['source']==digest(ROOT/'results.json') and digest(ROOT/'catch.pt')==source['model']
    rows={x['index']:x['model'] for x in audit['rows']}
    jobs=[(ROOT/'eval'/source['run'],r,rows[r['index']]) for r in source['rows'] if r['eligible'] and r['model']['active']]
    assert len(jobs)==60
    start=time.time();cases=[]
    OUT.mkdir(exist_ok=True,parents=True)
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        for i,x in enumerate(pool.imap(case,jobs),1):
            cases.append(x)
            if i%10==0:print(i,round(time.time()-start,1),flush=True)
    (OUT/'branches.json').write_text(json.dumps(dict(source=audit['source'],cases=cases),indent=2,allow_nan=False),encoding='utf8')
    for j,name in enumerate(MODES):
        w=[r['variants'][name] for r in cases]
        print(name,sum(x['category']=='stable' for x in w),np.median([x['measured'] for x in w],0))
if __name__=='__main__':main()
