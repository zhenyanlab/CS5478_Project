"""Recalculate results from delivered traces and verify screen, label, and test isolation."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dagger_compare import summarize
from dagger_fit import correction
from evaluate_active_catch import first_event,load
from pack_position_data import digest,read,write
from strict_airborne_data import airborne_ms,is_clear


def verify_result(cmd,post,r,contacts,tick):
    event=first_event(post)
    assert event==(len(post)-1,r["caught"]) and not r["timeout"]
    assert np.isfinite(cmd).all() and np.abs(cmd).max()<=1
    assert len(cmd)==(len(post)+9)//10 and len(post)*2==r["ms"]
    if r["active"]:
        assert r["caught"] and is_clear(r) and cmd[-1,6]>0
        assert airborne_ms(contacts,post,tick)==r["free_ms"]
        assert min(r["openings_mm"])>=1 and all(d>=1 for d in r["missed_close_travel_mm"])
        assert r["double"]==(len(r["close_ms"])>=2)


def audit(out):
    base=out.parent/"active93"
    ids=read(base/"split.json")
    old=read(base/"random_rows.json")
    same_ids={r["group"] for r in old}
    reserved=set(ids["validation"]+ids["test"])|same_ids
    plan=read(out/"plan.json")
    blind={g for row in plan["blind"] for g in row["groups"]}
    assert len(blind)==2400 and blind.isdisjoint(reserved|set(ids["train"]))
    training=[r["group"] for batch in plan["rounds"] for r in batch]
    assert len(training)==len(set(training))==1152 and not set(training)&(reserved|blind)
    stamps=read(out/"frozen.json")
    assert digest(base/"policy.pt")==stamps["active93"]
    for name in ("round1","round2","control1","control2"):
        load(out/name)
        if name in stamps:
            assert digest(out/name/"policy.pt")==stamps[name]
        assert digest(out/name/"reader.pt")==digest(base/"reader.pt")
    corrected=labels=0
    with ZipFile(out/"evidence.zip") as z:
        assert z.testzip() is None
        for k in (1,2):
            data=read(out/f"collection{k}.json")
            assert data["summary"]["model"]==stamps["active93" if k==1 else "round1"]
            assert [r["group"] for r in data["rows"]]==[r["group"] for r in plan["rounds"][k-1]]
            for row in data["rows"]:
                if not row["labels"]:
                    continue
                corrected+=1
                assert not row["original"]["active"]
                with np.load(BytesIO(z.read(f"labels{k}/{row['group']}.npz"))) as d:
                    verify_result(d["commands"],d["post"],row["original"],d["contacts"],row["tick"])
                    for case in row["labels"]:
                        j=case["step"]
                        correction(d,j)
                        verify_result(d[f"solution{j}"],d[f"trace{j}"],case["stats"],d["contacts"],row["tick"])
                        assert case["stats"]["active"]
                        labels+=1
        assert labels==read(out/"round2/fit.json")["corrections"]
        info=dict(corrected=corrected,labels=labels)
        for stage in ("blind","same"):
            data=read(out/f"{stage}_results.json")
            rows=data["rows"]
            assert len(rows)==(480 if stage=="blind" else 240)
            for i,row in enumerate(rows):
                if stage=="blind":
                    assert row["group"] in plan["blind"][i]["groups"]
                else:
                    assert row["group"]==old[i]["group"]
                with np.load(BytesIO(z.read(f"{stage}/{i}.npz"))) as d:
                    for name,r in row["results"].items():
                        cmd,post=d[f"{name}_actions"],d[f"{name}_post"]
                        verify_result(cmd,post,r,d["contacts"],int(d["release_tick"]))
                        if r["active"]:
                            event=first_event(d[f"{name}_passive"][:len(post)])
                            assert r["needed_motion"]==bool(not event or not event[1])
            info[stage]=summarize(rows)
            assert info[stage]==data["summary"]
        oracle=read(out/"oracle_results.json")
        assert [r["group"] for r in oracle["rows"]]==[r["group"] for r in old]
        for i,row in enumerate(oracle["rows"]):
            if row["success"]:
                with np.load(BytesIO(z.read(f"oracle/{row['group']}.npz"))) as d,np.load(BytesIO(z.read(f"same/{i}.npz"))) as release:
                    verify_result(d["actions"],d["post"],row["stats"],release["contacts"],int(release["release_tick"]))
        info["expert"]=oracle["summary"]
        info["evidence_sha256"]=digest(out/"evidence.zip")
    write(out/"audit.json",info)
    print(corrected,labels,info["blind"]["round2"],info["same"]["round2"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    audit(p.parse_args().out)
