"""Generate independent moving strikes and retain one verified expert rescue per scene."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from compare_contact_paths import at, trial
from contact_trigger_expert import consecutive_free, export, mp, prefix, st, write
from feedback_intercept import attempt
from moving_dataset import Monitor, carry
from natural_impacts import FULL_ARM_CAMERA, group_id
from post_loss import recovery_opening
from wide_impacts import run


def collect(job):
    out, index, bank = job
    group = group_id("train", 100000+index)
    folder = out/"train"/str(group)
    receipt = folder/"verified.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    run((out,group,1,722805,True,"heavy","train","natural"))
    result = dict(group=group, status="no_release")
    case_file = folder/"cases.json"
    if case_file.exists() and json.loads(case_file.read_text())[0]["status"] == "eligible":
        ends,snaps,observed,nominal,target,start,_ = prefix(folder)
        monitor = Monitor(nominal)
        with patch.object(mujoco,"mj_step",monitor):
            for t in range(start,start+100):
                st.step_legal(nominal,carry(nominal,target(t)))
                if monitor.ground:
                    break
        passive = bool(monitor.ground or observed[:,1].any())
        result["status"] = "expert_missed" if passive else "passive_held"
        rng = np.random.default_rng([72315,group])
        candidates = rng.permutation(len(bank))[:16]
        for mode_index in rng.permutation(2):
            tick = ends[mode_index]
            if tick is None or not passive:
                continue
            sim = snaps[tick][0]
            prior = consecutive_free(observed[:tick][::-1])
            for idx in candidates:
                with recovery_opening(10):
                    _,peak,seq = attempt(sim,bank[idx])
                if peak < 4:
                    continue
                info,cmd,post,_ = trial(sim,lambda s,j:at(seq,j),prior,passive)
                if not info["caught"]:
                    continue
                mode = ("immediate","delayed")[mode_index]
                name = f"heavy72_{group}_0_0"
                windows = export(folder,out/"dataset",name,mode,(cmd,post),info["free_ms"]//2)
                result.update(status="accepted",name=name,mode=mode,windows=windows,free_ms=info["free_ms"])
                break
            if result["status"] == "accepted":
                break
    write(receipt,result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("old_expert",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=128)
    a=p.parse_args()
    for sub in ("data","labels"):
        (a.out/"dataset"/sub).mkdir(parents=True,exist_ok=True)
    plan=a.out/"plan.json"
    recipe=dict(seed=722805,ball_mass_kg=.08)
    if plan.exists():
        assert json.loads(plan.read_text())==recipe
    else:
        write(plan,recipe)
    write(a.out/"dataset/camera.json",FULL_ARM_CAMERA)
    old=json.loads((a.old_expert/"dataset/acceptance.json").read_text())["records"]
    bank=[json.loads((a.old_expert/"train"/f"{r['group']}.json").read_text())["results"][r["mode"]]["params"] for r in old]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=list(pool.imap_unordered(collect,[(a.out,i,bank) for i in range(a.count)]))
    rows.sort(key=lambda r:r["group"])
    selected=[r for r in rows if r["status"]=="accepted"]
    assert len({r["group"] for r in rows})==len(rows)
    assert {r["group"] for r in rows}.isdisjoint(r["group"] for r in old)
    write(a.out/"collection.json",rows)
    write(a.out/"dataset/acceptance.json",dict(records=selected))
    print("independent trials and accepted",len(rows),len(selected),flush=True)
