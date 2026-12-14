"""Verify held-out identities, event timing, paired controls, weights and decoded video."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse

import imageio.v2 as io
import numpy as np
import torch

from evaluate_active_catch import first_event,load,summary
from pack_position_data import read,write,digest
from strict_airborne_data import airborne_ms,is_clear
from train_active_catch import split


def verify(out):
    archive=out.parent/"random_positions92"
    rows=read(archive/"strict_training.json")
    ids=split(rows)
    assert ids==read(out/"split.json")
    groups=set(r["group"] for r in rows)
    groups.update(r["group"] for r in read(archive/"brief_or_close.json"))
    net,head,p=load(out)
    assert torch.isfinite(head(torch.zeros(1,len(p["mean"])))).all()
    assert read(out/"random_plan.json")["sha256"]==digest(out/"policy.pt")
    report={}
    with ZipFile(out/"traces.zip") as z:
        assert z.testzip() is None
        for stage in ("validation","test","random"):
            results=read(out/f"{stage}_rows.json")
            modes=list(results[0]["results"])
            measured=summary(results,modes)
            if stage=="random":
                assert len({r["group"] for r in results})==240
                assert groups.isdisjoint(r["group"] for r in results)
                measured["launches"]=sum(r["launches"] for r in results)
            else:
                assert [r["group"] for r in results]==ids[stage] and measured["expert"]==len(results)
            assert measured==read(out/f"{stage}_summary.json")
            for r in results:
                key=r.get("index",r["group"])
                with np.load(BytesIO(z.read(f"{stage}/{key}.npz"))) as d:
                    for mode in modes:
                        data=r["results"][mode]
                        post,cmd=d[mode+"_trace"],d[mode+"_actions"]
                        event=first_event(post)
                        assert event==(len(post)-1,data["caught"]) and not data["timeout"]
                        assert len(cmd)==(len(post)+9)//10 and data["ms"]==2*len(post)
                        assert np.isfinite(cmd).all() and np.abs(cmd).max()<=1
                        if mode=="grip_only":
                            assert not cmd[:,:3].any()
                        if data["active"]:
                            assert data["caught"] and is_clear(data) and cmd[-1,6]>0
                            assert min(data["openings_mm"])>=1
                            assert all(a>=1 for a in data["missed_close_travel_mm"])
                            assert data["double"]==(len(data["close_ms"])>=2)
                            if stage=="random":
                                assert airborne_ms(d["contacts"],post,int(d["release_tick"]))==data["free_ms"]
                            if mode=="network":
                                idle=first_event(d["matched_grip_trace"][:len(post)])
                                assert data["needed_motion"]==bool(not idle or not idle[1])
            report[stage]=measured
    info=read(out/"video.json")
    case=next(r for r in results if r["group"]==info["group"])
    assert case["results"]["network"]["double"] and info["release_to_grasp_ms"]==case["results"]["network"]["ms"]
    with io.get_reader(out/"grasp.mp4") as stream:
        assert stream.get_meta_data()["fps"]==25
        count=0
        for frame in stream:
            assert frame.shape==(560,1024,3) and frame.std()>1
            count+=1
        assert count==info["frames"]
    report["video"]=info
    report["traces_sha256"]=digest(out/"traces.zip")
    write(out/"audit.json",report)
    print("Verified",sum(report[s]["n"] for s in ("validation","test","random")),"episodes",count,"video frames")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    verify(p.parse_args().out)
