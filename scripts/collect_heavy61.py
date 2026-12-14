"""Generate jittered physical encounters on fresh training-only transport paths."""
import json
import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from moving_dataset import fork, carry, hold_action, Monitor, rescue, st, mp
from post_loss import recovery_opening
from train_moving import rebuild, SPHERE_CAMERA
from transport_path import path_for
from training.whole_frame import WholeHistory256
from training.full_arm_camera import FULL_ARM_CAMERA


@lru_cache(maxsize=2)
def starting_state(path):
    initial,warm=rebuild(path)
    with np.load(path/"start.npz") as z:_,target=path_for(z)
    b=fork(initial)
    for action in warm:st.step_legal(b,action)
    return initial,warm,b,target


def propose(original, rng, iteration):
    if iteration==0:return original.copy(),0
    # More widely perturbed trials are interleaved with nearby trials.
    amplitude=(.08,.25,.65,1.0)[iteration%4]
    spec=original.copy()
    spec["speed"]=float(np.clip(original["speed"]+rng.normal(0,1.45*amplitude),8,15))
    spec["offset"]=float(np.clip(original["offset"]+rng.normal(0,.009*amplitude),-.035,.035))
    spec["z_off"]=float(np.clip(original["z_off"]+rng.normal(0,.005*amplitude),-.05,-.002))
    return spec,int(rng.integers(0,1+math.ceil(amplitude*14)))


def test_branch(b,target,spec,shift,teacher):
    s=fork(b);carry_actions=[]
    for j in range(shift):
        a=carry(s,target(j));st.step_legal(s,a);carry_actions.append(a.copy())
    st.launch_ball(s,**spec)
    assert np.isclose(s.model.body_mass[s.ball_body],.08,rtol=0,atol=1e-12)
    if any(s.ball_geom in c.geom for c in s.data.contact):return
    monitor=Monitor(s);pre=[]
    with patch.object(mujoco,"mj_step",monitor):
        for j in range(25):
            a=carry(s,target(shift+j));st.step_legal(s,a);pre.append(a.copy())
            if monitor.free>=10 or monitor.invalid or monitor.ground or (j>=2 and not monitor.hit):break
    if not monitor.hit or monitor.invalid or monitor.ground or monitor.free<10:return
    contacts=np.asarray(monitor.rows);hit=np.argmax(contacts[:,2])
    if not contacts[:hit,3].all() or contacts[-10:,:2].any():return
    with recovery_opening(10):
        ok,actions,post=rescue(s,lambda b,j:teacher[j] if j<len(teacher) else hold_action(1))
    if not ok:return
    post=np.asarray(post.rows)
    assert len(post)>=6000 and post[-6000:,3].all() and not post[:,1].any()
    return carry_actions,pre,np.asarray(actions),post


def render(ready,spec,example,dest,name,preset=SPHERE_CAMERA):
    init,warm,_,_=ready
    carry_actions,pre,actions,post=example
    s=fork(init);sensor=WholeHistory256(camera=preset);prev=hold_action(1)
    frames=[];states=[];times=[]
    def tick(a,record):
        nonlocal prev
        if record:
            sensor.capture(s,prev);frames.append(sensor.frames[-1]);states.append(sensor.proprio[-1]);times.append(float(s.data.time))
        st.step_legal(s,a);prev=a
    try:
        history=[*warm,*carry_actions]
        for j,a in enumerate(history):tick(a,len(history)-j+len(pre)<=7)
        st.launch_ball(s,**spec)
        for j,a in enumerate(pre):tick(a,len(pre)-j<=7)
        monitor=Monitor(s)
        with recovery_opening(10),patch.object(mujoco,"mj_step",monitor):
            for a in actions:tick(a,True)
        np.testing.assert_array_equal(monitor.rows,post[:10*len(actions)])
    finally:sensor.close()
    assert len(frames)==len(actions)+7
    np.testing.assert_allclose(np.diff(times),.02,atol=1e-8)
    temp=dest.with_suffix(".partial.npz")
    np.savez_compressed(temp,name=name,frames=frames,proprio=np.stack([states[i:i+8] for i in range(len(actions))]),
                        y=actions[:,[0,1,2,6]],times=times,ball_mass_kg=.08,hit=True,held_steps=6000,
                        spec=json.dumps(spec),carry_ticks=len(carry_actions),timesteps_free=10,camera_preset=json.dumps(preset))
    temp.replace(dest)


def collect(job):
    root,key,quota,dataset,preset=job;g,k=map(int,key.split("_"))
    training=root/"train"/str(g);ready=starting_state(training)
    original=json.loads((training/"cases.json").read_text())[k]["spec"]
    assert original["ball_mass_kg"]==.08
    with np.load(root/"solutions"/(key+".npz")) as z:teacher=z["actions"]
    dest=dataset/"data";saved=0
    for i in range(30000):
        code=f"heavy61_{g}_{k}_{i}"
        file=dest/(code+".npz")
        if file.is_file():saved+=1
        else:
            spec,shift=propose(original,np.random.default_rng([61001,g,k,i]),i)
            result=test_branch(ready[2],ready[3],spec,shift,teacher)
            if result is not None:
                render(ready,spec,result,file,code,preset)
                saved+=1
        if saved==quota:
            return key,i+1,saved
    raise RuntimeError(f"Exhausted trials for {key}, kept {saved}")


def allocate_quota(current, target):
    """Equalize counts while preserving all committed demonstrations."""
    limits = dict(current)
    if sum(limits.values()) > target:
        raise ValueError("Existing samples exceed the target")
    for _ in range(target - sum(limits.values())):
        key = min(limits, key=lambda k: (limits[k], k))
        limits[key] += 1
    return limits


def diversity_proposal(original, group, case, trial):
    rng = np.random.default_rng([62001, group, case, trial])
    spec, shift = propose(original, rng, trial + 1)
    if trial % 4 in (0, 1):
        # A common launch pose across families enables matched kinematic comparisons.
        shift = 0
        spec["speed"] = float(rng.uniform(8, 15))
        spec["offset"] = float(np.clip(original["offset"] + rng.uniform(-.014,.014), -.035,.035))
        if trial % 4 == 1:
            spec["approach"] = str(rng.choice(["side","lateral","oblique"]))
    return spec, shift


def collect_slice(job):
    root, dataset, key, first, needed, include_reference = job
    g, k = map(int, key.split("_"))
    training = root / "train" / str(g)
    ready = starting_state(training)
    original = json.loads((training/"cases.json").read_text())[k]["spec"]
    assert original["ball_mass_kg"] == .08
    with np.load(root/"solutions"/(key+".npz")) as z:
        teacher = z["actions"]
    count = 0
    next_trial = first
    trials = list(range(first, min(first+64,30000)))
    if include_reference:
        trials.insert(0, -1)
    for trial in trials:
        if trial == -1:
            spec, shift = original.copy(), 0
            iteration = 0
        else:
            spec, shift = diversity_proposal(original, g, k, trial)
            iteration = 100000 + trial
            next_trial = trial + 1
        name = f"heavy61_{key}_{iteration}"
        file = dataset/"data"/(name+".npz")
        if file.exists():
            continue
        result = test_branch(ready[2],ready[3],spec,shift,teacher)
        if result is not None:
            render(ready,spec,result,file,name,FULL_ARM_CAMERA)
            count += 1
            if count == needed:
                break
    return key, next_trial, count


def collect_balanced(root, dataset, keys, target):
    samples = defaultdict(set)
    for file in (dataset/"data").glob("heavy*.npz"):
        if ".partial." not in file.name:
            _, group, case, iteration = file.stem.split("_")
            samples[f"{group}_{case}"].add(int(iteration))
    assert set(samples).issubset(keys)
    families = defaultdict(list)
    for key in keys:
        families[key.split("_")[0]].append(key)
    counts = {key:len(samples[key]) for key in keys}
    totals = {g:sum(counts[k] for k in members) for g,members in families.items()}
    group_limits = allocate_quota(totals, target)
    limits = {}
    for g, members in families.items():
        limits.update(allocate_quota({k:counts[k] for k in members}, group_limits[g]))
    cursor = {k:max((i-99999 for i in samples[k] if i>=100000), default=0) for k in keys}
    with mp.Pool(10, st.init, (mp.Lock(),)) as pool:
        while sum(counts.values()) < target:
            pending = sorted((k for k in keys if counts[k]<limits[k]), key=lambda k:(totals[k.split("_")[0]],counts[k],k))
            # Give each trajectory its first slot before scheduling its next family.
            slots = Counter()
            ordered = []
            for k in pending:
                g = k.split("_")[0]
                ordered.append((slots[g],k))
                slots[g] += 1
            jobs = [(root,dataset,k,cursor[k],min(4,limits[k]-counts[k]),not samples[k] and cursor[k]==0)
                    for _,k in sorted(ordered,key=lambda row:row[0])]
            for k, pos, gained in pool.imap_unordered(collect_slice, jobs):
                cursor[k] = pos
                counts[k] += gained
                totals[k.split("_")[0]] += gained
                if pos>=30000 and counts[k]<limits[k]:
                    raise RuntimeError(f"Exhausted diversity trials for {k}")
            print("Collected",sum(counts.values()),"across",sum(n>0 for n in totals.values()),"trajectories",flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]);target=int(sys.argv[2])
    dataset=Path(sys.argv[3]) if len(sys.argv)>3 else root
    dest=dataset/"data";dest.mkdir(exist_ok=True,parents=True)
    preset=FULL_ARM_CAMERA if dataset!=root else SPHERE_CAMERA
    if dataset!=root and json.loads((dataset/"camera.json").read_text())!=preset:
        raise ValueError("Full arm collection requires a matching camera manifest")
    if dataset != root:
        from natural_impacts import collect as collect_natural
        collect_natural(root,dataset,"train",target,8)
        sys.exit(0)
    keys=sorted(p.stem for p in (root/"solutions").glob("*.npz"))
    assert keys
    jobs=[(root,k,target//len(keys)+(j<target%len(keys)),dataset,preset) for j,k in enumerate(keys)]
    with mp.Pool(10,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(collect,jobs):print(row,flush=True)
    assert len(list(dest.glob("heavy*.npz")))==target
