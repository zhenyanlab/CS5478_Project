"""Fresh 80 g impacts on disjoint moving-arm training transports, one verified catch per path."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np

from contact_trigger_expert import first_free, fork, mp, save_npz, st, write
from diagnose_truth_pursuit import contact_row, run_observed
from evaluate_regrasp_attempts import physical_replay
from expand_corrective_data import excluded, read
from grasp_outcome import record_outcome
from moving_dataset import carry, STATE
from post_loss import recovery_opening
from run_visual_intercept import FULL_ARM_CAMERA, Sensor
from search_corrective_grasps import measure, proposals, trial
from train_binary_grasp import first_event
from transport_path import path_for
from data_generation.oracles.plan_c.future_trajectory import FN_PAD_MIN


SEED = 921214
SPEED = (8.,10.33,12.67,15.)
_renderer = None


def fast_contact(s):
    # Search only. Every retained trajectory is replayed with contact_row, including
    # all pre-release contacts. Avoid constructing unused contact geometry per step.
    ids=s.ids
    bodies=s.model.geom_bodyid
    obj=ids.object_body
    robot=ground=ball=0
    left=right=False
    force=np.empty(6)
    for i,c in enumerate(s.data.contact):
        a,b=bodies[c.geom1],bodies[c.geom2]
        if obj!=a and obj!=b:
            continue
        other=b if a==obj else a
        if other==s.ball_body:
            ball+=1
        elif other==0:
            ground+=1
        else:
            robot+=1
            if other==ids.left_body or other==ids.right_body:
                mujoco.mj_contactForce(s.model,s.data,i,force)
                if abs(force[0])>=FN_PAD_MIN:
                    if other==ids.left_body:
                        left=True
                    else:
                        right=True
    return [robot,ground,ball,left and right]


def strike(rng, bucket):
    angle, speed = divmod(bucket,3)
    return dict(approach="azimuth",heading_rad=float((angle+rng.random())*np.pi/4),
                elevation_rad=float(rng.uniform(-.40,.18)),speed=float(rng.uniform(*SPEED[speed:speed+2])),
                offset=float(rng.uniform(-.027,.027)),z_off=float(rng.uniform(-.045,.005)),ball_mass_kg=.08)


def restore(folder):
    # A single checkpoint before the observation history. All subsequent motion is integrated.
    s=st.configure(st.clone(st.base))
    with np.load(folder/"start.npz") as f:
        mujoco.mj_setState(s.model,s.data,f["state"],STATE)
        s.fsm.r_des=f["R"].copy()
        warm=f["warm"]
        _,target=path_for(f)
    mujoco.mj_forward(s.model,s.data)
    assert np.isclose(s.model.opt.timestep,.002) and len(warm)==10 and (warm[:,6]>.999).all()
    return s,warm,target


def pose(s):
    h=s.ids.hand_body
    point=s.data.xpos[h]+.103*s.data.xmat[h].reshape(3,3)[:,2]
    jac=np.empty((3,s.model.nv))
    mujoco.mj_jac(s.model,s.data,jac,None,point,h)
    return point,jac@s.data.qvel


def prepare(folder,delay):
    s,warm,target=restore(folder)
    pre=[]
    for j in range(-len(warm),delay):
        u=warm[j+len(warm)] if j<0 else carry(s,target(j))
        st.step_legal(s,u)
        pre.append(u)
        c=fast_contact(s)
        if not c[3] or c[1]:
            return None
    return s,np.asarray(pre),target


def crossing_path(rng,hand,pinch):
    # A moving Cartesian reference. The arm follows it through the usual joint
    # controller. Neither the arm nor the object is placed at the drawn point.
    low,high=((.385,.448),(.47,.53),(.55,.602))[int(rng.integers(3))]
    goal=rng.uniform([.410,-.078,low],[.510,.078,high])
    delta=goal-pinch
    steps=max(22,int(np.ceil(np.linalg.norm(delta)/rng.uniform(.0021,.0038))))
    bend=rng.uniform([-.030,-.030,-.015],[.030,.030,.015])
    def target(j):
        t=(j+5)/steps
        return hand+t*delta+np.sin(t*np.pi)*bend
    return goal,steps,target


def prepare_crossing(folder,rng):
    initial=prepare(folder,0)
    if initial is None:
        return None
    s,warm,_=initial
    goal,steps,target=crossing_path(rng,s.data.xpos[s.ids.hand_body].copy(),pose(s)[0])
    pre=list(warm)
    for j in range(steps):
        u=carry(s,target(j))
        observed=[]
        st.step_legal(s,u,after_substep=lambda b:observed.append(fast_contact(b)))
        if any(not c[3] or c[1] for c in observed):
            return None
        pre.append(u)
    if np.linalg.norm(pose(s)[0]-goal)>.025:
        return None
    return s,np.asarray(pre),target


def impact(start,target,delay,spec):
    s=fork(start)
    st.launch_ball(s,**spec)
    assert np.isclose(s.model.body_mass[s.ball_body],.08,rtol=0,atol=1e-12)
    if any(s.ball_geom in c.geom for c in s.data.contact):
        return None
    observed=[];commands=[];released=None;hit=None
    def monitor(sim):
        nonlocal released,hit
        row=fast_contact(sim)
        observed.append(row)
        if hit is None and row[2]:
            hit=(len(observed),*pose(sim))
        if released is None and hit is not None and not row[0] and not row[1]:
            released=fork(sim)
    for j in range(25):
        u=carry(s,target(delay+j))
        commands.append(u)
        st.step_legal(s,u,after_substep=monitor)
        if hit is None and j>=2:
            return None
        if released is None:
            continue
        trace=np.asarray(observed)
        if trace[:,1].any() or not trace[:hit[0]-1,3].all():
            return None
        if not trace[-10:,:2].any():
            tick=first_free(trace)
            assert np.isclose(released.data.time-start.data.time,.002*tick)
            return released,np.asarray(commands),trace,tick,hit
    return None


def history(folder,pre,commands,spec,observed,tick):
    s,_,_=restore(folder)
    snaps={};rows=[]
    t=-10*len(pre)
    def observe(sim):
        nonlocal t
        t+=1
        if t>0:
            rows.append(contact_row(sim))
        if tick-70<=t<=tick and (tick-t)%10==0:
            snaps[t]=fork(sim),u.copy()
    assert (pre[:,6]>.999).all() and (commands[:,6]>.999).all()
    for u in pre:
        st.step_legal(s,u,after_substep=observe)
    st.launch_ball(s,**spec)
    for u in commands:
        st.step_legal(s,u,after_substep=observe)
    np.testing.assert_array_equal(rows,observed)
    assert len(snaps)==8
    return snaps


def visual_replay(snaps,tick,actions,expected):
    global _renderer
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    sensor.renderer=_renderer
    frames=[];states=[];times=[]
    def capture(s,u):
        global _renderer
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,u)
        _renderer=sensor.renderer
        frames.append(sensor.frames[-1].copy())
        states.append(sensor.proprio[-1].copy())
        times.append(float(sample.data.time))
    for t in range(tick-70,tick,10):
        capture(*snaps[t])
    initial,previous=snaps[tick]
    def before(s,j):
        capture(s,actions[j-1] if j else previous)
    # Keep the post-action observations out of the expert's causal inputs.
    outcome_frames=[]
    def after_catch(s):
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,np.zeros(7,dtype=np.float32))
        outcome_frames.append(sensor.frames[-1].copy())
    outcome=record_outcome(fork(initial),actions,expected,contact_row,
                           before=before,on_frame=after_catch)
    outcome['outcome_frames']=np.stack(outcome_frames)
    assert len(outcome_frames)==len(outcome['outcome_ms'])
    np.testing.assert_allclose(np.diff(times),.02,rtol=0,atol=1e-8)
    idx=np.arange(len(actions))[:,None]+np.arange(8)
    return dict(frames=np.stack(frames),robot=np.stack(states)[idx],indices=idx,times=times,
                post=expected,actions=actions,grams=80,decision_step=0,**outcome)


def search(job):
    out,root,g,bucket,*options=job
    crossing=bool(options and options[0])
    marker=out/"rows"/f"{g}.json"
    if marker.exists():
        row=read(marker)
        assert row["bucket"]==bucket and row.get("crossing",False)==crossing
        return row
    rng=np.random.default_rng([SEED,g])
    delay=int(rng.integers(0,31))
    row=dict(group=g,bucket=bucket,delay=delay,success=False,launches=0,releases=0,trials=0)
    folder=root/"train"/str(g)
    ready=prepare_crossing(folder,rng) if crossing else prepare(folder,delay)
    if crossing:
        row["crossing"]=True
    if ready is not None:
        start,pre,target=ready
        delay=len(pre)-10
        row["delay"]=delay
        for i in range(16):
            spec=strike(rng,bucket)
            row["launches"]+=1
            outcome=impact(start,target,delay,spec)
            if outcome is None:
                continue
            initial,commands,observed,tick,hit=outcome
            if crossing and not (.4<hit[1][0]<.52 and abs(hit[1][1])<.09):
                continue
            if np.linalg.norm(hit[2])<.012:
                continue
            row["releases"]+=1
            shared=commands[(tick-1)//10]
            options=list(proposals(g+10000000*i,False))
            order=[16,0,18,17,1,21]
            if rng.random()<.5:
                order=[0,16,2,1,17,5]
            with recovery_opening(10):
                for k in order:
                    row["trials"]+=1
                    actions=trial(initial,shared,options[k],observe=fast_contact)
                    if actions is None:
                        continue
                    ok,cmd,trace=run_observed(fork(initial),lambda s,j:actions[j])
                    assert ok and first_event(trace)==(len(trace)-1,True)
                    np.testing.assert_array_equal(cmd,actions)
                    aperture,gap=physical_replay(initial,cmd,trace,True)
                    stats=measure(cmd,aperture)
                    if stats:
                        break
                else:
                    continue
            snaps=history(folder,pre,commands,spec,observed,tick)
            np.testing.assert_array_equal(snaps[tick][0].data.qpos,initial.data.qpos)
            np.testing.assert_array_equal(snaps[tick][0].data.qvel,initial.data.qvel)
            demo=visual_replay(snaps,tick,cmd,trace)
            save_npz(out/"demos"/f"{g}.npz",**demo,pre=pre,approach=commands,contacts=observed,
                     release_tick=tick,impact_xyz=hit[1],impact_velocity=hit[2],aperture=aperture,
                     release_qpos=initial.data.qpos,release_qvel=initial.data.qvel,group=g)
            row.update(success=True,catch_ms=2*len(trace),shared_first=bool(cmd[0,6]>0),
                       hit_tick=hit[0],release_tick=tick,strike=spec,impact_xyz=hit[1].tolist(),
                       impact_velocity=hit[2].tolist(),max_gap_mm=gap,**stats)
            break
    write(marker,row)
    return row


def plan(out):
    file=out/"plan.json"
    if not file.exists():
        used=excluded(out.parent)
        for f in out.parent.glob("retry_expansion*/scenes.json"):
            used.update(read(f)["groups"])
        root=Path(read(out.parent/"retry_expansion91/scenes.json")["source"])
        candidates=sorted(int(f.parent.name) for f in (root/"train").glob("*/start.npz")
                          if int(f.parent.name)>=800001 and int(f.parent.name) not in used
                          and (f.parent/"natural_outcome.json").exists())
        np.random.default_rng(SEED).shuffle(candidates)
        write(file,dict(seed=SEED,source=str(root),groups=candidates,excluded=sorted(used),grams=80))
    spec=read(file)
    assert spec["seed"]==SEED and len(set(spec["groups"]))==len(spec["groups"])
    assert set(spec["excluded"]).isdisjoint(spec["groups"])
    return Path(spec["source"]),spec["groups"]


def schedule(counts,quota,limit):
    remaining=[(counts[b]+k,b) for b in range(24) for k in range(quota-counts[b])]
    return [b for _,b in sorted(remaining)[:limit]]


def collect(out,quota,workers,crossing=False):
    for sub in ("rows","demos","jobs"):
        (out/sub).mkdir(exist_ok=True,parents=True)
    root,groups=plan(out)
    print("transports",len(groups),flush=True)
    counts=Counter();n=0;batch=0;doubles=0
    with mp.Pool(workers,st.init,(mp.Lock(),)) as pool:
        while min(counts[k] for k in range(24))<quota:
            if shutil.disk_usage(out).free<15*2**30:
                raise RuntimeError("Low disk space")
            f=out/"jobs"/f"{batch:04}.json"
            if not f.exists():
                buckets=schedule(counts,quota,192)
                assert n+len(buckets)<=len(groups),"More transports required"
                write(f,list(zip(groups[n:n+len(buckets)],buckets)))
            jobs=read(f)
            assert [j[0] for j in jobs]==groups[n:n+len(jobs)]
            rows=pool.map(search,[(out,root,g,b,crossing) for g,b in jobs],chunksize=1)
            for r in rows:
                if r["success"]:
                    counts[r["bucket"]]+=1
                    doubles+=int(len(r["close_ms"])==2)
            n+=len(rows);batch+=1
            progress=dict(paths=n,successes=sum(counts.values()),double=doubles,buckets=dict(counts),
                          target=quota*24,batches=batch)
            write(out/"progress.json",progress)
            print(time.strftime("%H:%M:%S"),n,sum(counts.values()),doubles,flush=True)
    assert all(counts[b]==quota for b in range(24))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--quota",type=int,default=420)
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--crossing",action="store_true")
    args=parser.parse_args()
    collect(args.out,args.quota,args.workers,args.crossing)
