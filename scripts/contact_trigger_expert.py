"""Compare two causal release triggers and export independently replayed training catches."""
import argparse
from pathlib import Path
import json

import numpy as np
import mujoco

from collect_heavy61 import starting_state
from feedback_intercept import feedback, search
from jaw_replay import replay
from moving_dataset import Monitor, carry, fork, hold_action, mp, st
from natural_impacts import FULL_ARM_CAMERA, write
from physical61 import camera, quantities
from post_loss import recovery_opening
from relational61 import sequence
from training.whole_frame import WholeHistory256


def first_free(contacts):
    hit = np.maximum.accumulate(contacts[:, 2] > 0)
    indices = np.flatnonzero(hit & (contacts[:, 0] == 0) & (contacts[:, 1] == 0))
    if not len(indices) or contacts[:indices[0]+1, 1].any():
        raise ValueError("No airborne release after impact")
    return int(indices[0])+1  # physical tick following projectile launch


def delayed_tick(rows):
    # Eleven successive 2 ms readings put the second trigger exactly 20 ms
    # after the first reading in the uninterrupted no-contact interval.
    start=first_free(rows)-1
    free=0
    for index in range(start,len(rows)):
        if rows[index,1]:
            break
        free=free+1 if rows[index,0]==0 else 0
        if free==11:
            return index+1
    return None


def prefix(folder, history=False):
    case = json.loads((folder/"cases.json").read_text())[0]
    with np.load(folder/"0.npz") as z:
        pre, contacts, final_q = z["pre"], z["contacts"], z["q"]
    assert case["status"]=="eligible" and case["spec"]["ball_mass_kg"] == .08
    assert (pre[:, 6] > .999).all() and not contacts[:,1].any() and contacts[:,2].any()
    assert contacts[:np.argmax(contacts[:,2]>0),3].all()
    early = first_free(contacts)
    initial,warm,_,target = starting_state(folder)
    late=delayed_tick(contacts)
    extra=[]
    if late is None:
        # Some archived prefixes end at the tenth reading. Extend the same
        # moving, closed-grip transport and keep its controller phase intact.
        b=fork(initial)
        for a in warm:st.step_legal(b,a)
        st.launch_ball(b,**case["spec"])
        for a in pre:st.step_legal(b,a)
        m=Monitor(b)
        from unittest.mock import patch
        with patch.object(mujoco,"mj_step",m):
            for j in range(len(pre),len(pre)+60):
                a=carry(b,target(j))
                extra.append(a)
                st.step_legal(b,a)
                late=delayed_tick(np.vstack([contacts,m.rows]))
                if late is not None or m.ground:break
    ends = (early, late)
    wanted = {e-10*j for e in ends if e is not None for j in range(8 if history else 1)}
    sim = fork(initial)
    assert np.isclose(sim.model.opt.timestep,.002)
    tick = -10*len(warm)
    snapshots, observed = {}, []
    launched = False
    def collect(s):
        nonlocal tick
        tick += 1
        if launched:
            c = st.contacts(s)
            observed.append([c["robot_contacts"], c["ground_contacts"], c["ball_contacts"], st.pad_bilateral(s)["bilateral"]])
        if tick in wanted:
            snapshots[tick] = (fork(s), action.copy(), launched)
    for action in warm:
        st.step_legal(sim,action,after_substep=collect)
    assert tick == 0
    st.launch_ball(sim,**case["spec"])
    assert np.isclose(sim.model.body_mass[sim.ball_body],.08)
    launched = True
    for j,action in enumerate([*pre,*extra]):
        st.step_legal(sim,action,after_substep=collect)
        if j+1==len(pre):
            np.testing.assert_allclose(sim.data.qpos,final_q,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(observed[:len(contacts)],contacts)
    assert set(snapshots)==wanted
    return ends,snapshots,np.asarray(observed),sim,target,j+1,case["spec"]


def consecutive_free(rows):
    free = (rows[:,0]==0) & (rows[:,1]==0)
    return int(np.flatnonzero(~free)[0]) if (~free).any() else len(free)


def simulate(folder, group, budget):
    ends,snaps,observed,nominal,target,next_step,_ = prefix(folder)
    results, solutions = {}, {}
    for mode,tick in zip(("immediate","delayed"),ends):
        if tick is None:
            results[mode] = dict(triggered=False,caught=False,tick=tick)
            continue
        sim = snaps[tick][0]
        prior_free = 1 if mode=="immediate" else 11
        assert consecutive_free(observed[tick-prior_free:tick])==prior_free
        trials,params,actions = search(sim,group,budget,minimum_post_free=max(0,10-prior_free))
        closed = False
        def policy(s,j):
            nonlocal closed
            if actions is not None:
                return actions[j] if j<len(actions) else hold_action(1)
            a,closed = feedback(s,params,closed,bool(st.pad_bilateral(s)["bilateral"]))
            return a
        metrics,cmd,post = replay(sim,policy)
        free = prior_free+consecutive_free(post)
        caught = bool(metrics["caught"] and free>=10)
        if caught:
            assert post[-6000:,3].all() and not post[:,1].any()
            solutions[mode] = (cmd,post)
        results[mode] = dict(triggered=True,tick=tick,trials=trials,caught=caught,
                             entry=metrics["first_entry"] is not None,free_steps=free,
                             held_12s=metrics["caught"],params=params.tolist())
    if solutions:
        # Continue the actual moving transport with its grip closed, from the
        # same unmodified nominal prefix. Reject a catch if it saves no fall.
        m=Monitor(nominal)
        from unittest.mock import patch
        with patch.object(mujoco,"mj_step",m):
            for j in range(next_step,next_step+100):
                st.step_legal(nominal,carry(nominal,target(j)))
                if m.ground:break
        for mode in list(solutions):
            passive_fell=bool(m.ground or observed[:,1].any())
            results[mode]["passive_fell"]=passive_fell
            if not passive_fell:
                results[mode]["caught"]=False
                del solutions[mode]
    return results,solutions


def save_npz(path, **fields):
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**fields)
    tmp.replace(path)


def export(folder,dataset,name,mode,solution,free):
    if folder.parent.name!="train":
        raise ValueError("Only training transports can supply demonstrations")
    ends,snaps,_,_,_,_,spec=prefix(folder,history=True)
    tick=ends[0 if mode=="immediate" else 1]
    sim,previous,_=snaps[tick]
    commands,post=solution
    ok,actions,verified=replay(sim,lambda s,j:commands[j] if j<len(commands) else hold_action(1))
    assert ok["caught"] and len(verified)>=6000 and verified[-6000:,3].all() and not verified[:,1].any()
    np.testing.assert_array_equal(actions,commands)
    np.testing.assert_array_equal(verified,post)
    assert (actions[:,3:6]==0).all()
    scene=camera(sim,FULL_ARM_CAMERA)
    sensor=WholeHistory256(camera=FULL_ARM_CAMERA)
    frames,states,times,labels,red=[],[],[],[],[]
    def capture(s,prev,launched):
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,prev)
        geom,visible=quantities(sample,scene,launched)
        frames.append(sensor.frames[-1])
        states.append(sensor.proprio[-1])
        times.append(float(sample.data.time))
        labels.append(geom)
        red.append(visible)
    try:
        for t in range(tick-70,tick,10):
            capture(*snaps[t])
        with recovery_opening(10):
            for a in actions:
                capture(sim,previous,True)
                st.step_legal(sim,a)
                previous=a
    finally:
        sensor.close()
    frames=np.stack(frames)
    assert frames.dtype==np.uint8 and (frames.max(axis=(1,2,3))>0).all()
    np.testing.assert_allclose(np.diff(times),.02,rtol=0,atol=1e-8)
    states=np.stack(states)
    np.testing.assert_allclose(states[8:,27:34],actions[:-1],rtol=0,atol=1e-6)
    assert np.isfinite(states).all() and np.isfinite(labels).all()
    ix=np.arange(len(actions))[:,None]+np.arange(8)
    save_npz(dataset/"data"/(name+".npz"),name=name,frames=frames,proprio=states[ix],
             times=times,y=actions[:,[0,1,2,6]],spec=json.dumps(spec),ball_mass_kg=.08,
             hit=True,held_steps=6000,timesteps_free=free,trigger=mode,trigger_tick=tick,
             camera_preset=json.dumps(FULL_ARM_CAMERA))
    save_npz(dataset/"labels"/(name+".npz"),name=name,physical=np.asarray(labels,np.float32),
             red_in_view=red,times=times)
    _,_,h,y,_,p,_=sequence(dataset,name)
    assert h.shape==(len(actions),8,54) and p.shape==(len(actions),21)
    np.testing.assert_array_equal(y[:,0],actions[:,[0,1,2,6]])
    return len(actions)


def run(job):
    root,split,out,group,budget=job
    dest=out/split/f"{group}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    folder=root/split/str(group)
    results,solutions=simulate(folder,group,budget)
    result=dict(group=group,split=split,results=results)
    if split=="train" and solutions:
        mode=next(iter(solutions))
        name=f"heavy67_{group}_0_0"
        windows=export(folder,out/"dataset",name,mode,solutions[mode],results[mode]["free_steps"])
        result.update(name=name,windows=windows,mode=mode)
    write(dest,result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=["train","test"])
    for key in ("root","manifest","out"):ap.add_argument(key,type=Path)
    ap.add_argument("--budget",type=int,default=240)
    args=ap.parse_args()
    (args.out/args.split).mkdir(parents=True,exist_ok=True)
    if args.split=="train":
        dataset=args.out/"dataset"
        for directory in ("data","labels"):(dataset/directory).mkdir(parents=True,exist_ok=True)
        camera_file=dataset/"camera.json"
        if camera_file.exists():
            assert json.loads(camera_file.read_text())==FULL_ARM_CAMERA
        else:
            write(camera_file,FULL_ARM_CAMERA)
    groups=json.loads(args.manifest.read_text())
    if isinstance(groups,dict):groups=groups["groups"]
    assert len(groups)==len(set(groups))
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(run,[(args.root,args.split,args.out,g,args.budget) for g in groups])
    stats={mode:{k:sum(bool(r["results"][mode].get(k)) for r in rows)
                 for k in ("triggered","entry","held_12s","caught")} for mode in ("immediate","delayed")}
    write(args.out/(args.manifest.stem+"_"+args.split+".json"),dict(n=len(rows),stats=stats,rows=rows))
    print(stats,flush=True)
