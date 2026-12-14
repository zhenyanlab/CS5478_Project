"""Evaluate the frozen controller on the first valid random release per new arm path."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_random_positions import impact, prepare, strike
from evaluate_active_catch import evaluate_scene, history, init, mp, read, save_npz, summary, write
from pack_position_data import digest


MODES=["network","black","grip_only","previous","repeat_latest"]


def fresh_jobs(base,seed):
    spec=read(base/"plan.json")
    used=set(spec["excluded"])
    for archive in (base/"verified").glob("*.zip"):
        with ZipFile(archive) as z:
            used.update(r["group"] for r in json.loads(z.read("manifest.json")))
    candidates=sorted(set(spec["groups"])-used)
    rng=np.random.default_rng(seed)
    rng.shuffle(candidates)
    return Path(spec["source"]),[dict(bucket=b,groups=candidates[i*20:(i+1)*20])
                                 for i,b in enumerate(list(range(24))*10)]


def run_case(job):
    out,root,seed,index,scenario=job
    dest=out/"random"
    marker=dest/f"{index}.json"
    if marker.exists():
        return read(marker)
    launches=0
    for g in scenario["groups"]:
        rng=np.random.default_rng([seed,g])
        delay=int(rng.integers(0,31))
        folder=root/"train"/str(g)
        ready=prepare(folder,delay)
        if ready is None:
            continue
        start,pre,target=ready
        for _ in range(16):
            spec=strike(rng,scenario["bucket"])
            launches+=1
            release=impact(start,target,delay,spec)
            if release is None:
                continue
            initial,approach,contacts,tick,hit=release
            if np.linalg.norm(hit[2])<.012:
                continue
            # Commit to this impact before any policy is evaluated.
            snaps=history(folder,pre,approach,spec,contacts,tick)
            np.testing.assert_array_equal(snaps[tick][0].data.qpos,initial.data.qpos)
            np.testing.assert_array_equal(snaps[tick][0].data.qvel,initial.data.qvel)
            results,arrays=evaluate_scene(out,snaps,tick,contacts,MODES)
            save_npz(dest/f"{index}.npz",group=g,pre=pre,approach=approach,contacts=contacts,
                     release_tick=tick,grams=80,**arrays)
            record=dict(group=g,index=index,bucket=scenario["bucket"],strike=spec,launches=launches,
                        impact_xyz=hit[1].tolist(),impact_velocity=hit[2].tolist(),results=results)
            write(marker,record)
            return record
    raise RuntimeError(f"No physical release in planned candidates {index}")


def run(out):
    root,scenarios=fresh_jobs(out.parent/"random_positions92",941214)
    assert len(set(g for s in scenarios for g in s["groups"]))==4800
    dest=out/"random"
    dest.mkdir(exist_ok=True)
    plan=dict(seed=941214,source=str(root),jobs=scenarios,sha256=digest(out/"policy.pt"))
    if (out/"random_plan.json").exists():
        assert plan==read(out/"random_plan.json")
    else:
        write(out/"random_plan.json",plan)
    with mp.Pool(12,init,(mp.Lock(),)) as pool:
        rows=pool.map(run_case,[(out,root,941214,i,s) for i,s in enumerate(scenarios)],chunksize=1)
    assert len({r["group"] for r in rows})==240
    report=summary(rows,MODES)
    report["launches"]=sum(r["launches"] for r in rows)
    write(out/"random_rows.json",rows)
    write(out/"random_summary.json",report)
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
