"""Independent checks on downloaded traces and CPU inference using actual saved models."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch

from contact_trigger_expert import first_free
from dagger_compare import paired
from evaluate_active_catch import first_event,load,encode
from motion_compare95 import VARIANTS
from pack_position_data import digest,read,write
from strict_airborne_data import airborne_ms,is_clear


@torch.inference_mode()
def check(out):
    torch.set_num_threads(1)
    plan=read(out/"blind_plan.json")
    data=read(out/"blind_results.json")
    rows=data["rows"]
    old=out.parent/"active93"
    ids=read(old/"split.json")
    groups={r["group"] for r in rows}
    assert len(groups)==len(rows)==480
    assert groups<=set(plan["groups"])
    assert groups.isdisjoint(set(ids["train"]+ids["validation"]+ids["test"]))
    assert np.bincount([r["bucket"] for r in rows]).tolist()==[20]*24
    flags={k:[] for k in VARIANTS};wins={k:[] for k in VARIANTS}
    models={}
    for name,files in plan["models"].items():
        folder=out.parent/"dagger94/round2" if name=="original" else out/name
        for file,sha in files.items():
            assert digest(folder/file)==sha
        reader,net,p=load(folder)
        assert (reader.motion is None)==(name in ("auxiliary","direct"))
        models[name]=p["mean"].numel()
        # Exercise the exported inference contract on real local RGB history.
    base=out.parent/"random_positions92"
    record=next(r for r in read(base/"strict_training.json") if r["group"] in ids["train"]
                and (base/r["shard"]).exists())
    with ZipFile(base/record["shard"]) as z, np.load(BytesIO(z.read(f"demos/{record['group']}.npz"))) as d:
        rgb=torch.from_numpy(d["frames"][d["indices"][0]])
        robot=torch.from_numpy(d["robot"][:1])
        assert tuple(rgb.shape)==(8,256,256,3)
        for name in models:
            folder=out.parent/"dagger94/round2" if name=="original" else out/name
            reader,net,p=load(folder)
            x=encode(reader,reader.marks(rgb)[None],robot,torch.zeros(1),include_motion=reader.motion is not None)
            y=net(((x-p["mean"])/p["std"]).clamp(-6,6))
            assert y.shape==(1,4) and torch.isfinite(y).all()
    black=[]
    with ZipFile(out/"traces.zip") as z:
        assert z.testzip() is None and len(z.namelist())==480
        for row in rows:
            assert row["strike"]["ball_mass_kg"]==.08
            with np.load(BytesIO(z.read(f"{row['index']}.npz"))) as d:
                tick=int(d["release_tick"])
                assert first_free(d["contacts"])==tick
                assert (d["pre"][:,6]>.999).all() and (d["approach"][:,6]>.999).all()
                for k in VARIANTS:
                    cmd,post=d[k+"_actions"],d[k+"_post"]
                    res=row["results"][k]
                    assert len(post)==res["ms"]//2 and len(cmd)==res["steps"]
                    assert np.isfinite(cmd).all() and abs(cmd).max()<=1.
                    assert first_event(post)==(len(post)-1,res["caught"])
                    if res["caught"]:
                        assert airborne_ms(d["contacts"],post,tick)==res["free_ms"]
                        if k=="black_auxiliary":
                            black.append(res["ms"])
                    if res["active"]:
                        assert res["caught"] and is_clear(res) and min(res["openings_mm"])>=1 and cmd[-1,6]>0
                        event=first_event(d[k+"_passive"][:len(post)])
                        assert res["needed_motion"]==bool(not (event and event[1]))
                    flags[k].append(res["caught"])
                    wins[k].append(res["active"])
    for k in VARIANTS:
        assert sum(wins[k])==data["summary"][k]["active"]
        assert sum(flags[k])==data["summary"][k]["caught"]
    report=dict(rollouts=len(rows)*len(VARIANTS),dimensions=models,black_ms=black,
                paired_caught={k+"_to_auxiliary":paired(flags[k],flags["auxiliary"])
                               for k in ("original","legacy","optimized","direct")},
                traces_sha256=digest(out/"traces.zip"),weights_verified=True,real_rgb_smoke_group=record["group"])
    write(out/"audit.json",report)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    check(p.parse_args().out)
