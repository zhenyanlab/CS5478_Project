"""Showcase selected impacts on one uninterrupted physical trajectory. Never score these draws."""
from pathlib import Path
import sys
import eval114
from eval114 import e
from film_six96 import Track,initial,pickup,path,history,impact,st,mp,carry,pose,fork,fast_contact,recovery_opening
from film_multiple_impacts import pickup as retrieve
from pack_position_data import write,read,digest
import numpy as np

def attempt(s,recent,spec,ground):
    launch=s.data.time
    r=impact(s,lambda j:path(launch+.02*(j+1)),0,spec)
    if r is None:return
    b,approach,ct,t,hit=r
    if hit[0]>=t or np.linalg.norm(hit[2])<.025:return
    snaps=history(recent,s,approach,spec,t)
    np.testing.assert_array_equal(snaps[t][0].data.qpos,b.data.qpos)
    arr={'contacts':ct}
    result=e.closed_loop(snaps,t,arr)
    if ground:
        if result['caught'] or not arr['model_post'][-1,1]:return
    elif not result['stable']:return
    track=Track()
    start=fork(s)
    st.launch_ball(start,**spec)
    assert abs(start.model.body_mass[start.ball_body]-.08)<1e-10
    launch_q=start.data.qpos.copy()
    for j,u in enumerate(approach[:(t+9)//10]):
        assert u[6]>.999
        track.step(start,u,'impact',min(10,t-10*j))
    np.testing.assert_array_equal(track.rows[-1][1],b.data.qpos)
    np.testing.assert_array_equal([r[2] for r in track.rows],ct[:t])
    with recovery_opening(10):
        for a in arr['model_actions']:track.step(b,a,'chase')
        for a in arr.get('model_extra',[]):track.step(b,a,'secure')
    for a in arr.get('model_fixed',[]):track.step(b,a,'hold')
    n=t+len(arr['model_post'])
    np.testing.assert_array_equal([r[2] for r in track.rows[t:n]],arr['model_post'])
    if ground:
        if np.linalg.norm(b.data.xpos[b.ids.object_body][:2]-[.49,0])>.29:return
        if not retrieve(b,track):return
        print('retrieved',b.data.xmat[b.ids.object_body,8],flush=True)
    else:
        np.testing.assert_array_equal([r[2] for r in track.rows[n-1:n+500]],arr['model_hold'])
    if not fast_contact(b)[3]:return
    meta=dict(launch=launch,hit=launch+.002*hit[0],release=launch+.002*t,
              event=launch+.002*n,end=b.data.time,spec=spec,model=result,
              hit_speed=float(np.linalg.norm(hit[2])),xyz=hit[1].tolist(),pickup=ground)
    return b,track,meta,launch_q

def run(folder,seed):
    pt=folder.parent/'catch.pt'
    folder.mkdir(parents=True,exist_ok=True)
    eval114.setup(mp.Lock(),pt)
    with np.load(folder.parent/'example.npz') as example:
        for _ in range(8):e.sim.model(example['rgb'][0],example['state'][0],0)
    s=initial();track=Track();pickup(s,track)
    events=[];rng=np.random.default_rng(seed)
    print('lift',s.data.time,flush=True)
    plan=folder/'takes.json'
    saved=read(plan) if plan.exists() else []
    for i in range(4):
        recent=[]
        ground=i==2
        delay=int(rng.integers(90,145))
        if i<len(saved):delay=saved[i]['delay']
        def move(n):
            for k in range(n):
                track.step(s,carry(s,path(s.data.time+.02)),'move',history=recent if k>=n-7 else None)
            assert all(r[2][3] for r in track.rows[-20:]),('lost during motion',i)
        move(delay)
        best=None;quality=-1.e6
        print('round',i+1,pose(s)[0],flush=True)
        for j in range(125):
            if i==3 and j==32:ground=True
            if i<len(saved):ground=saved[i]['pickup']
            if j and j%30==0 and not best:
                move(32);delay+=32
            spec=e.f.draw(rng)[2]
            if j%3==1:spec.update(elevation_rad=rng.uniform(-.15,.15),z_off=rng.uniform(-.042,-.005),speed=rng.uniform(8.,12.))
            if i<len(saved):spec=saved[i]['spec']
            result=attempt(s,recent,spec,ground)
            if result is not None:
                b,segment,meta,launch_q=result
                rel=b.data.xmat[b.ids.hand_body].reshape(3,3).T@(b.data.xpos[b.ids.object_body]-b.data.xpos[b.ids.hand_body])
                score=meta['model'].get('free_ms',0)-2500*abs(rel[2]-.10)-2000*abs(rel[0])+30*abs(b.data.xmat[b.ids.object_body,8])
                if score>quality:quality=score;best=result
                if ground or score>60 or i<len(saved) or i==3:break
            elif i<len(saved):
                print('reselect impact',i+1,flush=True)
                saved=saved[:i]
            if best and j>=19:break
            if (j+1)%30==0:print('screened',j+1,flush=True)
        if not best:raise RuntimeError(('no take',i))
        s,segment,meta,launch_q=best
        stamp,q,c,stage,g=track.rows[-1]
        assert abs(stamp-meta['launch'])<1.e-8
        # The projectile is initialized at the launch instant. Arm and object are unchanged.
        track.rows[-1]=(stamp,launch_q,c,stage,g)
        meta.update(delay=delay,screened=saved[i]['screened'] if i<len(saved) else j+1,start=len(track.rows))
        track.join(segment);events.append(meta)
        print('take',i+1,meta['model'],meta['end'],flush=True)
        write(plan,events+saved[i+1:])
    for _ in range(88):track.step(s,carry(s,path(s.data.time+.02)),'finish')
    assert all(r[2][3] for r in track.rows[-100:])
    times,q,ct,stage,grip=map(np.asarray,zip(*track.rows))
    cmds,modes,limits=map(np.asarray,zip(*track.commands))
    np.testing.assert_allclose(np.diff(times),.002,atol=1.e-9,rtol=0)
    assert sum(limits)==len(q)
    np.savez_compressed(folder/'trace.npz',times=times,q=q,ct=ct,stage=stage,cmds=cmds,modes=modes,limits=limits)
    write(folder/'source.json',dict(seed=seed,model=digest(pt),trace=digest(folder/'trace.npz'),seconds=float(times[-1])))
    print('complete',times[-1])
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
