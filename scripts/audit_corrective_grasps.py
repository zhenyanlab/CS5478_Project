"""Audit delivered corrective demonstrations and count distinct source scenes across archives."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from search_corrective_grasps import measure
from train_binary_grasp import first_event


def verify_demos(z,successes,decision_step=None):
    for r in successes:
        g=r["group"]
        widths=np.load(BytesIO(z.read(f"aperture/{g}.npy")))
        with np.load(BytesIO(z.read(f"demos/{g}.npz"))) as d:
            post,cmd=d["post"],d["actions"]
            assert len(widths)==len(post)+1 and len(post)*2==r["catch_ms"]
            assert first_event(post)==(len(post)-1,True)
            assert len(cmd)==(len(post)+9)//10 and cmd.shape[1]==7
            assert np.isfinite(cmd).all() and np.max(np.abs(cmd))<=1.
            assert int(d["grams"])==80 and np.isfinite(d["robot"]).all()
            assert d["robot"].shape==(len(cmd),8,54)
            frames=d["frames"]
            assert frames.shape==(len(cmd)+7,256,256,3)
            assert frames.std(axis=(1,2,3)).min()>1
            np.testing.assert_array_equal(d["indices"],np.arange(len(cmd))[:,None]+np.arange(8))
            if decision_step is not None:
                assert int(d["decision_step"])==decision_step
                assert frames.dtype==np.uint8 and np.isfinite(widths).all()
                assert np.isfinite(post).all() and np.isin(cmd[:,6],[-1.,1.]).all()
                assert bool(cmd[0,6]>0)==r["shared_first"]
                assert np.any(np.diff(frames,axis=0))
                np.testing.assert_array_equal(d["robot"][1:,:-1],d["robot"][:-1,1:])
            stats=measure(cmd,widths)
            assert stats and all(stats[k]==r[k] for k in stats)


def audit(root, *, prior_groups=None):
    old_ids=[]
    prior_retries=[]
    previous_labels={}
    with ZipFile(root/"verified_bc78"/"verified_catches.zip") as z:
        for r in json.loads(z.read("expanded_manifest.json")):
            old_ids.extend([r["group"]]*len(r["names"]))
    with ZipFile(root/"retry_expert83"/"positive_retries.zip") as z:
        for name in z.namelist():
            if name.endswith(".npz"):
                g=int(Path(name).stem.split("_")[-1])
                prior_retries.append(g)
                old_ids.append(g)
    for path in (root/"paired_decisions84"/"paired_decisions.zip",root/"unified_grasp87"/"added_data.zip"):
        with ZipFile(path) as z:
            for row in json.loads(z.read("manifest.json"))["rows"]:
                g=row["group"]
                assert g not in previous_labels
                previous_labels[g]=row["label"]
                if row.get("hold_caught"):
                    old_ids.append(g)
                if row.get("retry_caught"):
                    old_ids.append(g)
                    prior_retries.append(g)
    archive=root/"corrective89"/"corrections.zip"
    with ZipFile(archive) as z:
        assert z.testzip() is None
        records=json.loads(z.read("manifest.json"))["rows"]
        expected={g for g,label in previous_labels.items() if label in ("both","retry_only","neither")}
        assert {r["group"] for r in records}==expected and len(records)==len(expected)
        successes=[r for r in records if r["success"]]
        for row in records:
            assert row["previous"]==(previous_labels[row["group"]]!="neither")
        verify_demos(z,successes)
    ids=[r["group"] for r in successes]
    if prior_groups is not None:
        prior_groups.update(old_ids)
        prior_groups.update(previous_labels)
        prior_groups.update(ids)
    doubles=[r for r in successes if len(r["close_ms"])==2]
    return dict(old_records=len(old_ids),old_scenes=len(set(old_ids)),old_retry_records=len(prior_retries),
                old_retry_scenes=len(set(prior_retries)),new_records=len(ids),new_scenes=len(set(ids)-set(old_ids)),
                double_reclosures=len(doubles),double_on_old_misses=sum(not r["previous"] for r in doubles),
                total_records=len(old_ids)+len(ids),total_scenes=len(set(ids+old_ids)),
                retry_scenes=len(set(ids+prior_retries)),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    report=audit(root)
    (root/"corrective89"/"audit.json").write_text(json.dumps(report,indent=2))
    print(report)
