"""Build positive-only visual trajectories, fit a translation readout, test closed loop."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from contact_trigger_expert import mp, prefix, save_npz, st, write
from fit_initial_translation import apply_weights, features, load_head
from relational61 import load_model
from train_binary_grasp import first_event, score_episode, until_event
from train_closed_pursuit import run_episode
from train_contact_policy import rollout


def read(path):
    return json.loads(path.read_text())


def sources(out, expanded):
    runs = out.parent
    if expanded:
        return [(Path(r["root"])/"train"/str(r["group"]), r["group"], r["names"])
                for r in read(out/"new_manifest.json")]
    archive = runs/"closed_pursuit76"
    extra = {r["group"]: [k for k in ("track","predict") if r[k]["caught"]]
             for r in read(runs/"truth_pursuit77"/"rows.json") if r["split"]=="misses"}
    groups = []
    for r in read(archive/"train_manifest.json"):
        g = r["group"]
        with np.load(archive/"branches"/f"{g}.npz") as z:
            names = [f"option{k}" for k in np.flatnonzero(z["rewards"])]
        names.extend(extra.get(g, []))
        if names:
            groups.append((Path(r["root"])/"train"/str(g), g, names))
    assert len(groups)==95 and sum(len(names) for _,_,names in groups)==845
    return groups


def check_positive(post, recorded):
    if first_event(post) != (len(post)-1, True):
        raise ValueError("Expected an airborne grasp as the first terminal event")
    np.testing.assert_array_equal(post, recorded)


def build_group(job):
    folder, group, names, out, expanded = job
    dest = out/"data"/f"{group}.npz"
    if dest.is_file():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["names"], names)
            return group, len(names), len(z["y"])
    runs = out.parent
    model = load_model(runs/"contact_policy68"/"candidate", 256)
    old_head = load_head(runs/"diverse72"/"six_xyz.pt")
    ends, snaps, obs, *_ = prefix(folder, history=True)
    tick = ends[0]
    assert not obs[tick-1,:2].any()
    unique_frames, hashes = [], {}
    indices, states, xs, bases, targets, lengths, ms = [], [], [], [], [], [], []
    for name in names:
        if name.startswith("option"):
            _, _, actions, post, ok, limited = run_episode(model, old_head, tick, snaps, int(name[6:]))
            assert ok and not limited
        else:
            file = folder/(name+".npz") if expanded else runs/"truth_pursuit77"/f"misses_{group}_{name}.npz"
            with np.load(file) as z:
                actions, post = z["actions"], z["post"]
        assert (actions[:,6]==1).all() and not actions[:,3:6].any()
        start = len(xs)

        def observe(model, images, robot, plan):
            step = len(xs)-start
            x = features(model, images, robot)
            base = apply_weights(x, plan[:,0,:3], old_head) if step < 6 else plan[:,0,:3]
            ids = []
            for frame in images[0].numpy():
                digest = hashlib.blake2b(frame.tobytes(), digest_size=16).digest()
                if digest not in hashes:
                    hashes[digest] = len(unique_frames)
                    unique_frames.append(frame.copy())
                ids.append(hashes[digest])
            indices.append(ids)
            states.append(robot[0].numpy().copy())
            xs.append(x[0].numpy().copy())
            bases.append(base[0].numpy().copy())
            targets.append(actions[step,:3].copy())
            return torch.from_numpy(actions[step:step+1,:3])
        ok, replayed, contacts = rollout(model, tick, snaps, observe, len(actions),
                                           action_transform=always_close, recovery=until_event)
        end, caught, truncated = score_episode(contacts)
        assert ok and caught and not truncated
        check_positive(contacts[:end+1], post)
        np.testing.assert_array_equal(replayed, actions)
        assert len(xs)-start == len(actions)
        lengths.append(len(actions))
        ms.append(2*(end+1))
    save_npz(dest, names=np.array(names), lengths=lengths, grasp_ms=ms, frames=np.stack(unique_frames),
             indices=indices, robot=np.stack(states), x=np.stack(xs), base=np.stack(bases), y=np.stack(targets))
    return group, len(names), len(xs)


def always_close(step, command):
    action = command.copy()
    action[3] = 1.
    return action


def train(out, entries, name):
    # Each scene has equal influence; within each scene each positive trajectory has equal weight.
    parts = []
    for _, g, names in entries:
        with np.load(out/"data"/f"{g}.npz") as z:
            np.testing.assert_array_equal(names, z["names"])
            lengths = z["lengths"]
            weights = np.repeat(1/(len(lengths)*lengths), lengths)
            assert len(weights)==len(z["y"]) and z["robot"].shape==(len(weights),8,54)
            parts.append((z["x"], z["base"], z["y"], weights))
    x, base, y, w = [torch.from_numpy(np.concatenate(v)).double() for v in zip(*parts)]
    w = w / w.sum()
    mean = (w[:,None]*x).sum(0)
    spread = (w[:,None]*(x-mean).square()).sum(0).sqrt()
    widths = (256,54,x.shape[1]-310)
    scale = torch.cat([a.clamp_min(f)*n**.5 for a,n,f in zip(spread.split(widths),widths,(.05,.1,.01))])
    design = ((x-mean)/scale).clamp(-5,5)
    bias = (w[:,None]*(y-base)).sum(0)
    center = (w[:,None]*design).sum(0)
    d = design-center
    gram = d.T @ (w[:,None]*d)
    gram.diagonal().add_(.05)
    weights = torch.linalg.solve(gram, d.T @ (w[:,None]*(y-base-bias)))
    head = {k:v.float() for k,v in dict(mean=mean,scale=scale,weights=weights,bias=bias-center@weights).items()}
    torch.save(head, out/(name+".pt"))
    fitted = apply_weights(x.float(), base.float(), head)
    def mse(a):
        return float((w*(a-y).square().mean(1)).sum())
    return dict(scenes=len(entries), trajectories=sum(len(n) for _,_,n in entries),
                steps=len(y), action_mse_before=mse(base), action_mse_after=mse(fitted))


def test_case(job):
    out, g = job
    runs = out.parent
    model = load_model(runs/"contact_policy68"/"candidate",256)
    old = load_head(runs/"diverse72"/"six_xyz.pt")
    ends,snaps,obs,*_ = prefix(out/"fresh"/"test"/str(g), history=True)
    assert not obs[ends[0]-1,:2].any()
    row = {}
    for name in ("previous","bc845","expanded"):
        head = None if name=="previous" else load_head(out/(name+".pt"))
        step = 0
        def xyz(model, images, robot, plan):
            nonlocal step
            x = features(model, images, robot)
            base = apply_weights(x, plan[:,0,:3], old) if step<6 else plan[:,0,:3]
            step += 1
            return base if head is None else apply_weights(x, base, head)
        ok, actions, post = rollout(model, ends[0], snaps, xyz, 1000,
                                     action_transform=always_close, recovery=until_event)
        end, caught, limited = score_episode(post)
        assert ok==caught and not limited and (actions[:,6]==1).all()
        save_npz(out/"checks"/f"{g}_{name}.npz",post=post[:end+1],actions=actions)
        row[name] = int(caught)
    return dict(group=g, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("original","expanded","test"))
    a = p.parse_args()
    torch.set_num_threads(1)
    out = a.out
    for d in ("data","checks"):
        (out/d).mkdir(parents=True,exist_ok=True)
    original = sources(out,False)
    if a.stage in ("original","expanded"):
        extra = a.stage=="expanded"
        items = sources(out,True) if extra else original
        with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
            list(pool.imap_unordered(build_group,[(f,g,n,out,extra) for f,g,n in items]))
        all_items = original + items if extra else original
        assert len(all_items)==len({g for _,g,_ in all_items})
        name = "expanded" if extra else "bc845"
        report = train(out,all_items,name)
        write(out/(name+"_manifest.json"),[dict(group=g,folder=str(f),names=n) for f,g,n in all_items])
        write(out/(name+"_train.json"),report)
        print(report,flush=True)
    else:
        groups = [r["group"] for r in read(out/"fresh"/"primary2000.json")]
        used = {r["group"] for r in read(out/"expanded_manifest.json")}
        assert len(groups)==len(set(groups))==48 and used.isdisjoint(groups)
        with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
            rows = pool.map(test_case,[(out,g) for g in groups])
        write(out/"test_rows.json",rows)
        summary = {k:dict(total=len(rows),caught=sum(r[k] for r in rows),
                          gained=sum(r[k]>r["previous"] for r in rows),
                          lost=sum(r[k]<r["previous"] for r in rows))
                   for k in ("previous","bc845","expanded")}
        write(out/"summary.json",summary)
        print(summary,flush=True)
