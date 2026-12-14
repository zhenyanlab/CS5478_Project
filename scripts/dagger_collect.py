"""Query a physics expert at learner-visited states, retaining only replayable recoveries."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_random_positions import impact, prepare, strike, fast_contact
from evaluate_active_catch import (history,init,mp,read,save_npz,score,write,run_policy,rollout,
                                   first_event,fork,recovery_opening)
from pack_position_data import digest
from search_corrective_grasps import proposals,trial,pinch_distance


def plan(out):
    base=out.parent/"active93"
    data=out.parent/"random_positions92"
    spec=read(data/"plan.json")
    used=set(spec["excluded"])
    for archive in (data/"verified").glob("*.zip"):
        with ZipFile(archive) as z:
            used.update(r["group"] for r in json.loads(z.read("manifest.json")))
    for job in read(base/"random_plan.json")["jobs"]:
        used.update(job["groups"])
    candidates=sorted(set(spec["groups"])-used)
    rng=np.random.default_rng(951214)
    rng.shuffle(candidates)
    assert len(candidates)>=3168
    train=set(read(base/"split.json")["train"])
    known=sorted(r["group"] for r in read(data/"verified/strict_training.json")
                 if r["group"] in train and r["shard"].startswith("remote_"))
    rng.shuffle(known)
    arms=[dict(group=g,bucket=i%24) for i,g in enumerate(candidates[:768])]
    rounds=[arms[i*384:(i+1)*384]+[dict(group=g) for g in known[i*192:(i+1)*192]] for i in range(2)]
    blind=[dict(groups=candidates[768+i*5:773+i*5],bucket=i%24) for i in range(480)]
    spec=dict(source=spec["source"],rounds=rounds,blind=blind,seed=951214)
    file=out/"plan.json"
    if file.exists():
        assert read(file)==spec
    else:
        write(file,spec)
    return spec


def random_release(root,seed,g,bucket):
    rng=np.random.default_rng([seed,g])
    folder=root/"train"/str(g)
    delay=int(rng.integers(0,31))
    ready=prepare(folder,delay)
    if ready is None:
        return None
    start,pre,target=ready
    for _ in range(16):
        spec=strike(rng,bucket)
        release=impact(start,target,delay,spec)
        if release is None:
            continue
        initial,approach,contacts,tick,hit=release
        if np.linalg.norm(hit[2])<.012:
            continue
        snaps=history(folder,pre,approach,spec,contacts,tick)
        np.testing.assert_array_equal(snaps[tick][0].data.qpos,initial.data.qpos)
        np.testing.assert_array_equal(snaps[tick][0].data.qvel,initial.data.qvel)
        return snaps,tick,contacts,spec,pre,approach
    return None


def known_release(out,root,row):
    g=row["group"]
    with ZipFile(out.parent/"random_positions92"/"verified"/row["shard"]) as z:
        from io import BytesIO
        with np.load(BytesIO(z.read(f"demos/{g}.npz"))) as d:
            tick=int(d["release_tick"])
            pre,approach,contacts=d["pre"],d["approach"],d["contacts"]
            snaps=history(root/"train"/str(g),pre,approach,row["strike"],contacts,tick)
            np.testing.assert_array_equal(snaps[tick][0].data.qpos,d["release_qpos"])
    return snaps,tick,contacts,row["strike"],pre,approach


def candidates(g,j):
    options=list(proposals(g+100000*j,False))
    # An already open gripper can close immediately. Do not force a fresh opening.
    for i,wait in enumerate([0,1,2,0,1,0,2,3]):
        _,_,_,_,look,gain,axis,speed=options[16+i]
        yield (0,wait,None,0,look,gain,axis,speed)
    for i in (16,18,20,22):
        yield options[i]


def find_label(initial,state,commands,contacts,tick,g,j):
    if pinch_distance(state)>.15:
        return None
    for params in candidates(g,j):
        with recovery_opening(10):
            suffix=trial(state,commands[j-1],params,observe=fast_contact)
        if suffix is None:
            continue
        full=np.concatenate([commands[:j],suffix])
        cmd,post=rollout(initial,lambda s,k:full[k],len(full))
        np.testing.assert_array_equal(cmd,full)
        check=score(initial,cmd,post,contacts,tick)
        if check["active"]:
            return cmd,post,check
    return None


def worker(job):
    out,root,round_no,scenario=job
    base=out.parent/"active93" if round_no==1 else out/"round1"
    folder=out/f"labels{round_no}"
    g=scenario["group"]
    marker=folder/f"{g}.json"
    if marker.exists():
        return read(marker)
    known="shard" in scenario
    release=(known_release(out,root,scenario) if known else
             random_release(root,951214,g,scenario["bucket"]))
    row=dict(group=g,known=known,release=release is not None,labels=[])
    if release is not None:
        snaps,tick,contacts,spec,pre,approach=release
        initial=snaps[tick][0]
        states={}
        def visit(s,j,x):
            if 1<=j<=5:
                states[j]=fork(s),x
        cmd,post=run_policy(base,"network",snaps,tick,observe_state=visit)
        result=score(initial,cmd,post,contacts,tick)
        row.update(original=result,strike=spec,tick=tick)
        if not result["active"]:
            saved=dict(commands=cmd,post=post,pre=pre,approach=approach,contacts=contacts)
            for j,(state,x) in states.items():
                found=find_label(initial,state,cmd,contacts,tick,g,j)
                if found is None:
                    continue
                full,trace,check=found
                np.testing.assert_array_equal(trace[:10*j],post[:10*j])
                row["labels"].append(dict(step=j,stats=check))
                saved.update({f"x{j}":x,f"solution{j}":full,f"trace{j}":trace})
            if row["labels"]:
                save_npz(folder/f"{g}.npz",**saved)
    write(marker,row)
    return row


def run(out,round_no):
    spec=plan(out)
    root=Path(spec["source"])
    lookup={r["group"]:r for r in read(out.parent/"random_positions92/verified/strict_training.json")}
    folder=out/f"labels{round_no}"
    folder.mkdir(exist_ok=True,parents=True)
    model=out.parent/"active93" if round_no==1 else out/"round1"
    baseline=digest(model/"policy.pt")
    stamp=folder/"parent.txt"
    if stamp.exists():
        assert stamp.read_text()==baseline
    else:
        stamp.write_text(baseline)
    jobs=[(out,root,round_no,lookup[r["group"]] if "bucket" not in r else r)
          for r in spec["rounds"][round_no-1]]
    with mp.Pool(14,init,(mp.Lock(),)) as pool:
        rows=pool.map(worker,jobs,chunksize=1)
    report=dict(releases=sum(r["release"] for r in rows),
                corrected=sum(bool(r["labels"]) for r in rows),
                fresh_corrected=sum(bool(r["labels"]) and not r["known"] for r in rows),
                labels=sum(len(r["labels"]) for r in rows),
                model=baseline)
    write(out/f"collection{round_no}.json",dict(summary=report,rows=rows))
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("round",type=int,choices=(1,2))
    args=p.parse_args()
    run(args.out,args.round)
