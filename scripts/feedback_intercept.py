"""State-feedback simulation teacher. Search and training outputs stay split by scene."""
import argparse
import json
from pathlib import Path

import numpy as np

from brake_intercept import solve
from check_horizontal_direction import horizontal_speed
from envs.simulation.grasp_quality import body_twist
from impact_intercept import restore
from jaw_replay import legacy, replay
from moving_dataset import fork, hold_action, mp, rescue, st
from natural_impacts import FULL_ARM_CAMERA, write
from physical61 import camera, quantities
from post_loss import recovery_opening


# Lookahead, position gain, velocity matching, vertical feed-forward,
# axial target along the cylinder, close lead time, allowed lateral miss,
# post-close braking and measured hand-velocity compensation.
LOW = np.array([.015, 8., .25, -1.8, -.025, .01, .008, .05, 0.])
HIGH = np.array([.10, 55., 2., .05, .025, .09, .050, 1., 1.])


def feedback(sim, params, closed, bilateral):
    look, gain, match, drop, offset, lead, tolerance, brake, damping = params
    d, ids = sim.data, sim.ids
    rh = d.xmat[ids.hand_body].reshape(3,3)
    arm = .103*rh[:,2]
    axis = d.xmat[ids.object_body].reshape(3,3)[:,2]
    velocity, spin = body_twist(sim.model,d,ids.object_body)
    hand_v, hand_w = body_twist(sim.model,d,ids.hand_body)
    hand_v += np.cross(hand_w,arm)
    target_v = velocity + np.cross(spin,offset*axis)
    error = d.xpos[ids.object_body] + offset*axis - d.xpos[ids.hand_body] - arm
    gravity = sim.model.opt.gravity
    relative = target_v-hand_v
    forecast = error + relative*look + .5*gravity*look**2
    v = match*target_v + gain*forecast + damping*relative
    v[2] += drop
    at_close = rh.T @ (error + relative*lead + .5*gravity*lead**2)
    close = closed or bilateral or (np.linalg.norm(at_close[:2]) < tolerance and abs(at_close[2]) < .032)
    if close:
        v *= brake
    if bilateral:
        v = .15*target_v
    return st._action_from(sim,v,np.zeros(3),st.TAU_SECURE if close else st.TAU_OPEN), close


def attempt(initial, params):
    s = fork(initial)
    actions = []
    closed = bilateral = False
    streak = peak = 0
    best = float("inf")
    for _ in range(25):
        action, closed = feedback(s,params,closed,bilateral)
        actions.append(action)
        st.step_legal(s,action)
        if st.contacts(s)["ground_contacts"]:
            break
        pads = st.pad_bilateral(s)
        bilateral = bool(pads["bilateral"])
        streak = streak+1 if bilateral else 0
        peak = max(peak,streak)
        d, ids = s.data,s.ids
        pinch = d.xpos[ids.hand_body] + .103*d.xmat[ids.hand_body].reshape(3,3)[:,2]
        diff = pinch - d.xpos[ids.object_body]
        axis = d.xmat[ids.object_body].reshape(3,3)[:,2]
        diff = diff - np.clip(diff @ axis,-.025,.025)*axis
        best = min(best,float(np.linalg.norm(diff)) - .012*pads["any_pad"] - .035*streak)
        if streak >= 6:
            break
    return best,peak,actions


def search(sim, group, budget, *, minimum_post_free=0):
    rng = np.random.default_rng([66017,group])
    elite = []
    with recovery_opening(10):
        for i in range(budget):
            if i < 20 or i % 4 == 0:
                p = rng.uniform(LOW,HIGH)
            else:
                center = elite[rng.integers(len(elite))][1]
                p = np.clip(center+rng.normal(size=len(LOW))*(HIGH-LOW)*(.16 if i%2 else .07),LOW,HIGH)
            score, peak, seq = attempt(sim,p)
            elite.append((score,p))
            elite.sort(key=lambda item:item[0])
            del elite[8:]
            if peak >= 4:
                if minimum_post_free:
                    # Reject a grip-preservation trajectory before simulating
                    # the twelve-second hold. This tests the same first command
                    # as the full replay without modifying the search state.
                    first_contacts=[]
                    def sample(b):
                        contact=st.contacts(b)
                        first_contacts.append(contact["robot_contacts"] or contact["ground_contacts"])
                    st.step_legal(fork(sim),seq[0],after_substep=sample)
                    if any(first_contacts[:minimum_post_free]):
                        continue
                ok, actions, monitor = rescue(fork(sim),lambda s,j:seq[j] if j<len(seq) else hold_action(1))
                if ok and not np.asarray(monitor.rows)[:minimum_post_free,:2].any():
                    return i+1,p,actions
    return budget,elite[0][1],None


def run_case(job):
    root, split, out, group, baseline_dir, budget = job
    folder = root/split/str(group)
    case = json.loads((folder/"cases.json").read_text())[0]
    assert case["spec"]["ball_mass_kg"] == .08
    if split == "test":
        solve((root,baseline_dir,f"{group}_0",10,budget,split,65032))
    baseline = json.loads((baseline_dir/f"{group}_0.json").read_text())
    sim = restore(folder,case)
    assert np.isclose(sim.model.body_mass[sim.ball_body],.08)
    trials,p,solution = search(sim,group,budget)
    closed = False
    def candidate(s,j):
        nonlocal closed
        if solution is not None:
            return solution[j] if j < len(solution) else hold_action(1)
        a,closed = feedback(s,p,closed,bool(st.pad_bilateral(s)["bilateral"]))
        return a
    row, actions, post = replay(sim,candidate)
    if row["caught"]:
        assert len(post)>=6000 and post[-6000:,3].all() and not post[:,1].any()
        np.savez_compressed(out/f"verified_{group}.npz",actions=actions,post=post)
    if baseline["success"]:
        with np.load(baseline_dir/f"{group}_0.npz") as z:
            old_actions = z["actions"]
        original,_,_ = replay(sim,lambda s,j:old_actions[j] if j<len(old_actions) else hold_action(1))
    else:
        original,_,_ = replay(sim,lambda s,j:legacy(s,baseline["x"],j))
    assert original["caught"] == baseline["success"]
    physical,_ = quantities(sim,camera(sim,FULL_ARM_CAMERA),True)
    speed = horizontal_speed(camera(sim,FULL_ARM_CAMERA),physical[6:9],physical[9:12])
    result = dict(group=group,screen_speed=speed,baseline=original,candidate=row,params=p.tolist(),trials=trials)
    write(out/f"replay_{group}.json",result)
    return result


def freeze_test(root, out):
    manifest = out/"test_groups.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    strata = {-1:[],1:[]}
    for row in json.loads((root/"primary2000.json").read_text()):
        folder = root/"test"/str(row["group"])
        sim = restore(folder,json.loads((folder/"cases.json").read_text())[0])
        scene = camera(sim,FULL_ARM_CAMERA)
        phy,_ = quantities(sim,scene,True)
        speed = horizontal_speed(scene,phy[6:9],phy[9:12])
        side = 1 if speed>0 else -1
        if abs(speed)>50 and len(strata[side])<8:
            strata[side].append(row["group"])
        if min(map(len,strata.values()))==8:
            break
    if min(map(len,strata.values()))<8:
        raise ValueError("More eligible independent impacts needed")
    groups = strata[-1]+strata[1]
    write(manifest,groups)
    return groups


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("train","test"))
    for key in ("root","old","out"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    st.init(mp.Lock())
    if args.split=="train":
        groups=json.loads((args.old/"manifest.json").read_text())["groups"]
        baseline=args.old
    else:
        groups=freeze_test(args.root,args.out)
        baseline=args.out/"test_diagnostics"
        baseline.mkdir(exist_ok=True)
    jobs=[(args.root,args.split,args.out,g,baseline,240) for g in groups]
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(run_case,jobs)
    summary={}
    for name in ("baseline","candidate"):
        summary[name]=dict(entry=sum(r[name]["first_entry"] is not None for r in rows),
                           caught=sum(r[name]["caught"] for r in rows),
                           left=sum(r[name]["caught"] for r in rows if r["screen_speed"]<0),
                           right=sum(r[name]["caught"] for r in rows if r["screen_speed"]>0))
    write(args.out/"comparison.json",dict(n=len(rows),summary=summary,records=rows))
    print(summary,flush=True)
