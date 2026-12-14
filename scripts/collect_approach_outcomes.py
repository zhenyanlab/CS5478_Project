"""Measure short-horizon pursuit distances by branching the same MuJoCo state."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from contact_trigger_expert import consecutive_free, fork, mp, prefix, save_npz, st, write
from fit_initial_translation import apply_weights, features, load_head
from post_loss import recovery_opening
from relational61 import load_model
from train_contact_policy import rollout, strict_catch
from train_pursuit_feedback import STEPS


def alternatives(action, rng):
    # Axis probes and diagonals, preserving the original gripper command.
    diagonals=rng.choice([-1.,1.],size=(8,3))*rng.uniform(.25,.85,size=(8,1))
    changes=np.vstack([np.zeros(3),.55*np.eye(3),-.55*np.eye(3),diagonals])
    return np.clip(action[None,:3]+changes,-1,1).astype(np.float32)


def branch_distance(sim, measured, first, second):
    branch=fork(sim)
    grounded=False
    def contact(s):
        nonlocal grounded
        grounded=grounded or bool(st.contacts(s)["ground_contacts"])
    gaps=[]
    for action in (first,second):
        st.step_legal(branch,action,after_substep=contact)
        measured.qpos[:]=branch.data.qpos
        mujoco.mj_kinematics(branch.model,measured)
        h=branch.ids.hand_body
        hand=measured.xpos[h]+.103*measured.xmat[h].reshape(3,3)[:,2]
        gaps.append(1000*float(np.linalg.norm(hand-measured.xpos[branch.ids.object_body])))
    return gaps,grounded


def collect(job, *, candidate=None):
    scenes, base, previous, out, group=job
    ends,snaps,before,*_=prefix(scenes/"train"/str(group),history=True)
    model=load_model(base,256)
    head=load_head(previous/"six_xyz.pt")
    blocks=[]
    for mode,tick in enumerate(ends):
        if tick is None:continue
        states,encoded,plans=[],[],[]
        def snapshot(sim,j,hidden,geom):
            if j<STEPS:states.append(fork(sim))
            return geom
        def command(model,images,robot,plan):
            x=features(model,images,robot)
            encoded.append(x[0].numpy().copy())
            plans.append(plan[0,0,:3].numpy().copy())
            return apply_weights(x,plan[:,0,:3],head)
        _,actions,post=rollout(model,tick,snaps,command,STEPS,geometry_probe=snapshot)
        # All selected collection records were verified to fall under passive transport.
        caught=strict_catch(post,consecutive_free(before[:tick][::-1]),True)
        for j in range(min(STEPS,len(actions)-1)):
            sim=states[j]
            measured=mujoco.MjData(sim.model)
            if candidate is None:
                choices=alternatives(actions[j],np.random.default_rng([73012,group,mode,j]))
            else:
                predicted=apply_weights(torch.from_numpy(encoded[j][None]),torch.from_numpy(plans[j][None]),
                                        load_head(candidate))[0].numpy()
                choices=np.stack((actions[j,:3],predicted))
            gaps,ground=[],[]
            with recovery_opening(10):
                for xyz in choices:
                    change=actions[j].copy()
                    change[:3]=xyz
                    distances,touched=branch_distance(sim,measured,change,actions[j+1])
                    gaps.append(distances)
                    ground.append(touched)
            assert ground[0]==bool(post[10*j:10*(j+2),1].any())
            protected=caught or bool(st.pad_bilateral(sim)["bilateral"])
            blocks.append((encoded[j],plans[j],choices,gaps,ground,protected,mode,j))
    assert blocks
    keys=("x","base","choices","gaps","ground","protected","mode","step")
    folder="branches" if candidate is None else "validation"
    save_npz(out/folder/f"{group}.npz",**{k:np.stack(col) for k,col in zip(keys,zip(*blocks))})
    return dict(group=group,states=len(blocks),variants=len(blocks)*len(choices))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("scenes","base","previous","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    rows=json.loads((a.scenes/"collection.json").read_text())
    groups=[r["group"] for r in rows if r["status"] in ("accepted","expert_missed")]
    assert len(set(groups))==len(groups)
    (a.out/"branches").mkdir(parents=True,exist_ok=True)
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        result=pool.map(collect,[(a.scenes,a.base,a.previous,a.out,g) for g in groups])
    write(a.out/"collection.json",result)
    print("scenes, states, simulated alternatives",len(result),sum(r["states"] for r in result),sum(r["variants"] for r in result))
