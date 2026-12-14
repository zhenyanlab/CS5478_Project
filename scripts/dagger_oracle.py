"""Measure search success on the exact active93 random releases. Never use these labels for fitting."""
import argparse
from pathlib import Path
import numpy as np

from collect_random_positions import fast_contact
from evaluate_active_catch import history,init,mp,read,rollout,save_npz,score,write
from search_corrective_grasps import proposals,trial


def restore_random(base,row):
    source=Path(read(base/"random_plan.json")["source"])
    with np.load(base/"random"/f"{row['index']}.npz") as d:
        assert int(d["group"])==row["group"] and int(d["grams"])==80
        tick=int(d["release_tick"]);contacts=d["contacts"]
        snaps=history(source/"train"/str(row["group"]),d["pre"],d["approach"],row["strike"],contacts,tick)
    return snaps,tick,contacts


def expert(job):
    out,row=job
    base=out.parent/"active93"
    g=row["group"]
    snaps,tick,contacts=restore_random(base,row)
    initial,first=snaps[tick]
    # The same action generator and search order as the data generator.
    # Report both one-shot and multi-branch search to distinguish their costs.
    rng=np.random.default_rng([941214,g])
    rng.integers(0,31)
    from collect_random_positions import strike
    for _ in range(16):
        if strike(rng,row["bucket"])==row["strike"]:
            break
    else:
        raise ValueError("Strike seed mismatch")
    order=[16,0,18,17,1,21] if rng.random()>=.5 else [0,16,2,1,17,5]
    options=list(proposals(g,False))
    order+= [i for i in range(len(options)) if i not in order]
    report=dict(group=g,network=row["results"]["network"]["active"],success=False)
    from post_loss import recovery_opening
    with recovery_opening(10):
        for n,i in enumerate(order,1):
            act=trial(initial,first,options[i],observe=fast_contact)
            if act is None:
                continue
            cmd,post=rollout(initial,lambda s,j:act[j],len(act))
            result=score(initial,cmd,post,contacts,tick)
            if result["active"]:
                report.update(success=True,branch=i,stats=result)
                save_npz(out/"oracle"/f"{g}.npz",actions=cmd,post=post)
                break
    report["tried"]=n
    return report


def run(out):
    (out/"oracle").mkdir(exist_ok=True,parents=True)
    rows=read(out.parent/"active93"/"random_rows.json")
    assert len({r["group"] for r in rows})==240
    with mp.Pool(14,init,(mp.Lock(),)) as pool:
        results=pool.map(expert,[(out,r) for r in rows],chunksize=1)
    info=dict(n=len(rows),network=sum(r["network"] for r in results),
              both=sum(r["network"] and r["success"] for r in results),
              by_budget={str(k):sum(r["success"] and r["tried"]<=k for r in results) for k in (1,6,16,32)})
    write(out/"oracle_results.json",dict(summary=info,rows=results))
    print(info)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
