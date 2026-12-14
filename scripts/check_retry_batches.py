"""Audit the random and targeted exports together and run the actual policy on recorded inputs."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import torch

from audit_retry_expansion import audit_archive, audit, read, write
from compare_joint_policy import branch_features, load_reader, weights, sha
from diversify_retries import bins


@torch.inference_mode()
def forward(folder,model,rows):
    reader=load_reader(model)
    head,p=weights(model)
    config=read(model.parent/"fit.json")[model.name]
    assert sha(model/"motion.pt")==config["reader"] and sha(model/"policy.pt")==config["policy"]
    total=initial_open=expert_open=0
    with ZipFile(folder/"corrections.zip") as z:
        for r in rows:
            if not r["success"]:
                continue
            with np.load(BytesIO(z.read(f"demos/{r['group']}.npz"))) as d:
                rgb=torch.from_numpy(d["frames"])
                robot=torch.from_numpy(d["robot"])
                marks=reader.marks(rgb)[d["indices"]]
                n=len(robot)
                tick=torch.arange(n)
                pred=reader.predict(reader.vector(marks,robot,tick))
                features=branch_features(marks,pred,robot,tick)
                scores=head(((features-p["mean"])/p["scale"]).clamp(-6,6))
                assert pred.shape==(n,6) and features.shape==(n,38)
                assert scores.shape==(n,5) and torch.isfinite(scores).all()
                expert_open+=int(d["actions"][0,6]<0)
                initial_open+=int(scores[0,3]<0)
                total+=n
    return dict(windows=total,model_opens_first=initial_open,expert_opens_first=expert_open)


def distribution(impacts):
    a=np.asarray([bins(c) for c in impacts])
    def hist(v,k):
        return np.bincount(v,minlength=k).tolist()
    return dict(n=len(a),direction=hist(a[:,0]//3,8),speed=hist(a[:,0]%3,3),
                direction_speed=np.bincount(a[:,0],minlength=24).reshape(8,3).tolist(),
                z_lateral=np.bincount(a[:,1],minlength=9).reshape(3,3).tolist(),
                elevation=hist(a[:,2],3),arm_span=[hist(v,3) for v in a[:,3:].T])


def check(root):
    used=set()
    old=audit(root,prior_groups=used)
    total=dict(records=old["total_records"],scenes=old["total_scenes"],
               retries=old["old_retry_records"]+old["new_records"],
               retry_scenes=old["retry_scenes"],double=old["double_reclosures"])
    groups=[]
    batches={}
    for name in ("retry_expansion90","retry_expansion91"):
        folder=root/name
        stats=audit_archive(folder,used)
        rows=read(folder/"manifest.json")["rows"]
        used.update(r["group"] for r in rows)
        for key in total:
            total[key]+=stats["double" if key=="double" else "demos"]
        impacts=read(folder/"impacts.json")
        groups.extend(zip(rows,impacts))
        stats["wins_distribution"]=distribution([c for r,c in zip(rows,impacts) if r["success"]])
        stats["offline"]={}
        for model in ("frozen","joint"):
            result=forward(folder,root/"joint_policy88"/model,rows)
            assert result["windows"]==stats["action_windows"]
            stats["offline"][model]=result
        print(name,stats,flush=True)
        batches[name]=stats
        write(folder/"verified_batch.json",stats)
    for key in ("strike","span"):
        assert len(set(str(c[key]) for r,c in groups))==len(groups)
    summary=dict(total=total,all_scenes=distribution([c for r,c in groups]),
                 successes=distribution([c for r,c in groups if r["success"]]),
                 double=distribution([c for r,c in groups if r["success"] and len(r["close_ms"])==2]),
                 batches=batches)
    write(root/"retry_expansion91"/"combined_audit.json",summary)
    print(total,summary["successes"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check(p.parse_args().root)
