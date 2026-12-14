"""Smoke-test the archived training inputs using saved weights. No optimizer or simulator."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from compare_joint_policy import branch_features, load_reader, weights, sha
from pack_position_data import read,write


@torch.inference_mode()
def run(dest):
    data=read(dest/"strict_training.json")
    selected={}
    for r in data:
        side=r["shard"].split("_")[0]
        selected.setdefault((side,r["bucket"]),r)
    assert len(selected)==96
    models=dest.parent/"joint_policy88"
    checks=read(models/"fit.json")
    report={}
    for name in ("joint","frozen"):
        path=models/name
        assert sha(path/"motion.pt")==checks[name]["reader"]
        assert sha(path/"policy.pt")==checks[name]["policy"]
        reader=load_reader(path)
        head,params=weights(path)
        steps=0
        groups=[]
        for r in selected.values():
            with ZipFile(dest/r["shard"]) as z,np.load(BytesIO(z.read(f"demos/{r['group']}.npz"))) as d:
                rgb=torch.from_numpy(d["frames"])
                robot=torch.from_numpy(d["robot"])
                marks=reader.marks(rgb)[d["indices"]]
                n=len(robot)
                tick=torch.arange(n)
                pred=reader.predict(reader.vector(marks,robot,tick))
                x=branch_features(marks,pred,robot,tick)
                y=head(((x-params["mean"])/params["scale"]).clamp(-6,6))
                assert x.shape==(n,38) and y.shape==(n,5) and torch.isfinite(y).all()
                assert n==r["steps"]
                steps+=n
                groups.append(r["group"])
        report[name]=dict(scenes=len(groups),windows=steps,groups=groups)
        print(name,len(groups),steps)
    write(dest/"input_check.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    run(p.parse_args().dest)
