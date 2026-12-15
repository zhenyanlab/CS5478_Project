"""Screen film takes and replay a single physical six-impact sequence."""
from pathlib import Path
import argparse
import numpy as np
import mujoco
from controllers.nominal import grasp_orientation
from collect_random_positions import st,mp,fast_contact,pose,fork,carry,impact,first_free
from evaluate_active_catch import run_policy,init,score,recovery_opening
from film_multiple_impacts import drive
from pack_position_data import write,read,digest

SEED=881219
N=6


class Track:
    def __init__(self):
        self.rows=[]
        self.commands=[]
    def step(self,s,u,stage,limit=10,history=None):
        start=len(self.rows)
        if history is not None:history.append((fork(s),u.copy()))
        def observe(b):
            if len(self.rows)-start>=limit:return
            self.rows.append((b.data.time,b.data.qpos.copy(),fast_contact(b),stage,u[6]))
        st.step_legal(s,u,after_substep=observe)
        self.commands.append((u.copy(),stage,limit))
        return self.rows[start:]
    def join(self,other):
        self.rows.extend(other.rows)
        self.commands.extend(other.commands)


def initial():
    s=st.configure(st.clone(st.base))
    s.fsm.r_des=grasp_orientation()
    return s


def pickup(s,t):
    cfg=st.plan(SEED,1)[0]
    low=[.5,0,.136+cfg["offset_z"]]
    for target,opened,stage in [([.5,0,.26],True,"approach"),(low,True,"descend"),
                                ([.5,0,.49],False,"lift"),(cfg["target"],False,"lift")]:
        for _ in range(350):
            t.step(s,drive(s,target,opened),stage)
            if np.linalg.norm(s.data.xpos[s.ids.hand_body]-target)<.004:break
        else:raise RuntimeError(stage)
        if target is low:
            for _ in range(24):t.step(s,drive(s,target),"pickup")
    for _ in range(cfg["wait"]):t.step(s,drive(s,cfg["target"]),"lift")
    assert fast_contact(s)[3]


def path(time):
    a=.99*time
    return np.array([.49+.08*np.cos(a),.203*np.sin(a),.603+.065*np.sin(.79*a+.8)])


def reseat(s,t):
    """Place the cylinder upright on the surface, reopen, center and lift physically."""
    H=s.ids.hand_body;O=s.ids.object_body
    def hand():return s.data.xpos[H].copy()
    def obj():return s.data.xpos[O].copy()
    for j in range(200):
        delta=np.array([.5,0,.033])-obj()
        t.step(s,drive(s,hand()+delta),'lower')
        if np.linalg.norm(delta)<.004 or fast_contact(s)[1]:break
    with recovery_opening(10):
        for j in range(40):
            t.step(s,drive(s,hand(),True),'center')
    for j in range(55):
        t.step(s,drive(s,obj()+[0,0,.099],True),'center')
    target=hand()
    for j in range(24):
        t.step(s,drive(s,target),'regrip')
    for j in range(150):
        t.step(s,drive(s,[.50,0,.58]),'relift')
        if hand()[2]>.57:break
    print('regrip',obj(),fast_contact(s),flush=True)
    assert fast_contact(s)[3] and obj()[2]>.25


def history(recent,start,approach,spec,tick):
    snaps={}
    b=fork(recent[-7][0]);t=-70
    def observe(sim):
        nonlocal t
        t+=1
        if tick-70<=t<=tick and (tick-t)%10==0:
            snaps[t]=fork(sim),u.copy()
    for _,u in recent[-7:]:
        st.step_legal(b,u,after_substep=observe)
    np.testing.assert_array_equal(b.data.qpos,start.data.qpos)
    st.launch_ball(b,**spec)
    for u in approach:
        st.step_legal(b,u,after_substep=observe)
        if t>=tick:break
    assert len(snaps)==8
    return snaps


def take(s,recent,spec,model,known=None,expert=None):
    tm=s.data.time
    release=impact(s,lambda j:path(tm+.02*(j+1)),0,spec)
    if release is None:return 'no_release'
    b,approach,contacts,tick,hit=release
    if np.linalg.norm(hit[2])<.025:return 'slow'
    snaps=history(recent,s,approach,spec,tick)
    np.testing.assert_array_equal(snaps[tick][0].data.qpos,b.data.qpos)
    if known is not None:
        from evaluate_active_catch import rollout
        actions=np.array(known)
        u,post=rollout(b,lambda _,j:actions[j],len(actions))
    elif expert is not None:
        from search_corrective_grasps import trial
        from evaluate_active_catch import rollout
        with recovery_opening(10):
            actions=trial(b,approach[(tick-1)//10],expert,observe=fast_contact)
        if actions is None:return 'miss'
        u,post=rollout(b,lambda _,j:actions[j],len(actions))
    else:
        u,post=run_policy(model,'network',snaps,tick)
    stats=score(b,u,post,contacts,tick)
    if not stats["active"]:return 'miss'
    t=Track();start=fork(s)
    st.launch_ball(start,**spec)
    for k,a in enumerate(approach[:(tick+9)//10]):
        t.step(start,a,'impact',min(10,tick-k*10))
    assert len(t.rows)==tick
    np.testing.assert_array_equal(t.rows[-1][1],b.data.qpos)
    with recovery_opening(10):
        for a in u:t.step(b,a,'chase')
    np.testing.assert_array_equal(np.array([r[2] for r in t.rows[tick:tick+len(post)]]),post)
    anchor=b.data.xpos[b.ids.hand_body].copy()
    for j in range(25):
        t.step(b,carry(b,anchor),'secure')
        if fast_contact(b)[1]:return 'slipped'
    if not all(r[2][3] for r in t.rows[-50:]) or any(r[2][1] for r in t.rows):return 'unstable'
    info=dict(spec=spec,tick=tick,hit=hit[0],speed=float(np.linalg.norm(hit[2])),actions=u.tolist(),expert=expert,
              grip=hit[1].tolist(),duration=len(post),stats=stats)
    return b,t,info


def simulate(out,model,seed=0):
    import collections
    out.mkdir(exist_ok=True,parents=True)
    s=initial();full=Track();pickup(s,full)
    print("picked up",s.data.time,flush=True)
    events=[];plan=out/'plan.json'
    saved=read(plan) if plan.exists() else []
    for i in range(N):
        if seed>=20 and (i==3 or (i>3 and seed%2==0)):
            reseat(s,full)
        recent=[]
        delay=[102,95,100,128,85,115][i]+seed%7*5
        if i<len(saved):delay=saved[i].get('delay',delay)
        for k in range(delay):
            full.step(s,carry(s,path(s.data.time+.02)),'move',history=recent if k>=delay-7 else None)
        assert all(r[2][3] for r in full.rows[-20:]),('lost in transit',i)
        rng=np.random.default_rng([961215,i,delay,seed])
        pool=[r["strike"] for r in read(model.parent/"blind_results.json")["rows"]
              if r["results"]["legacy"]["active"]]
        rng.shuffle(pool)
        print('local object',s.data.xmat[s.ids.hand_body].reshape(3,3).T@(s.data.xpos[s.ids.object_body]-s.data.xpos[s.ids.hand_body]),s.data.xmat[s.ids.object_body].reshape(3,3)[:,2],flush=True)
        counts=collections.Counter()
        best=None;value=-1
        print("round",i+1,pose(s)[0],np.linalg.norm(pose(s)[1]),flush=True)
        for j in range(270):
            if j and j%25==0 and not best:
                delay+=34
                recent=[]
                for k in range(34):
                    full.step(s,carry(s,path(s.data.time+.02)),'move',history=recent if k>=27 else None)
                assert all(r[2][3] for r in full.rows[-20:])
                print("new pose",pose(s)[0],flush=True)
            spec=dict(approach="azimuth",heading_rad=float(rng.uniform(0,2*np.pi)),
                      elevation_rad=float(rng.uniform(-.32,.18)),speed=float(rng.uniform(8,15)),
                      offset=float(rng.uniform(-.027,.027)),z_off=float(rng.uniform(-.045,.005)),
                      ball_mass_kg=.08)
            if j%4==0:spec=pool[(j//4)%len(pool)]
            elif j%4==1:
                spec.update(z_off=float(rng.uniform(-.01,.01)),elevation_rad=float(rng.uniform(-.25,.05)))
            elif j%4==2:
                spec.update(z_off=float(rng.uniform(-.044,-.03)),elevation_rad=float(rng.uniform(-.18,.08)))
            if seed>=7 and j%3!=0:
                spec.update(elevation_rad=float(rng.uniform(-.18,.15)),z_off=float(rng.uniform(-.052,-.016)),speed=float(rng.uniform(8.,12.)))
            if i<len(saved):spec=saved[i]["spec"]
            expert=None
            if i<len(saved):expert=saved[i].get("expert")
            elif 10<=seed<=12 and i in (3,4):
                expert=(0,1,None,0,.045,40.,float(rng.uniform(-.009,.009)),1.)
            if 13<=seed<=16 and i>=len(saved):
                spec.update(elevation_rad=float(rng.uniform(.12,.53)),z_off=float(rng.uniform(-.021,.012)),speed=float(rng.uniform(8.,13.)))
                expert=None
            result=take(s,recent,spec,model,saved[i].get('actions') if i<len(saved) else None,expert)
            if isinstance(result,str):
                counts[result]+=1
                if i<len(saved):
                    if 'actions' in saved[i]:raise RuntimeError((i,result))
                    saved=saved[:i]
            else:
                b,t,e=result
                rel=b.data.xmat[b.ids.hand_body].reshape(3,3).T@(b.data.xpos[b.ids.object_body]-b.data.xpos[b.ids.hand_body])
                print("candidate",i+1,j,rel.round(3),round(b.data.xmat[b.ids.object_body,8],2),flush=True)
                if i>=len(saved) and i<N-1 and (abs(b.data.xmat[b.ids.object_body,8])<.60 or not .073<rel[2]<.137):
                    counts['tilted']+=1
                    continue
                stt=e['stats']
                counts["held"]+=1
                quality=stt["free_ms"]+min(stt["max_gap_mm"]*3,60)+45*stt["double"]-6000*abs(.10-rel[2])-3500*abs(rel[0])
                if best is None or quality>value:
                    best=result;value=quality
                if i<len(saved) or (quality>115 and stt["double"]) or (j>=20 and quality>70):break
            if (j+1)%25==0:print(i+1,j+1,counts,flush=True)
            if j>=19 and best:break
        if best is None:raise RuntimeError((i,counts))
        s,t,e=best
        e.update(index=i+1,start=len(full.rows),command=len(full.commands),
                 attempts=j+1,screening=dict(counts),delay=delay)
        if i<len(saved):
            e.update(attempts=saved[i]["attempts"],screening=saved[i]["screening"])
        full.join(t);events.append(e)
        print("held",i+1,e["stats"],e["attempts"],flush=True)
        write(plan,events+saved[i+1:])
    for k in range(90):full.step(s,carry(s,path(s.data.time+.02)),'finish')
    assert all(r[2][3] for r in full.rows[-50:])
    times,q,ct,stage,grip=map(np.asarray,zip(*full.rows))
    cmds,modes,limits=map(np.asarray,zip(*full.commands))
    np.testing.assert_allclose(np.diff(times),.002,atol=1e-9,rtol=0)
    write(out/'events.json',events)
    np.savez_compressed(out/'sim.npz',times=times,q=q,ct=ct,stage=stage,grip=grip,
                        cmds=cmds,modes=modes,limits=limits)
    write(out/'source.json',dict(seed=seed,policy=digest(model/'policy.pt'),reader=digest(model/'reader.pt'),
                                 trace=digest(out/'sim.npz'),variant=model.name))
    print('simulation complete',times[-1],len(q))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('stage')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--rounds',type=int,default=6)
    args=p.parse_args()
    N=args.rounds
    init(mp.Lock())
    if args.stage=='simulate':simulate(args.out,args.out.parent/'legacy',args.seed)
