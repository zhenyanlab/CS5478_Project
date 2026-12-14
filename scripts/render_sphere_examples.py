"""Render first success and first failure after frozen-checkpoint evaluation."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.sphere_rescue_policy import load_sphere_policy
from training.sphere_rescue import episode


def render_examples(out,device):
    selection=json.loads((out/"selection.json").read_text()) if (out/"selection.json").exists() else {}
    model_dir=selection.get("model_dir","model")
    folder=out/model_dir/"test_learned_normal"
    reports=json.loads((folder/"episodes.json").read_text())
    torch.set_num_threads(1)
    _,predict,_=load_sphere_policy(out/model_dir/"best.pt",device)
    selected=[]
    for outcome in (True,False):
        candidates=[r for r in reports if r["success"]==outcome]
        if not candidates:continue
        original=candidates[0]
        cfg=original["config"]
        source=folder/cfg["scene_id"]
        if (source/"replay.mp4").exists():
            dest=source
        else:
            dest=out/model_dir/"selected_videos"/cfg["scene_id"]
            if dest.exists():raise FileExistsError(dest)
            replay,_,_=episode(cfg,"learned",policy=predict,output=dest,render=True,retain_examples=False)
            assert replay["success"]==outcome and replay["physics_steps"]==original["physics_steps"]
            a=list(csv.DictReader((source/"contacts.csv").open()))
            b=list(csv.DictReader((dest/"contacts.csv").open()))
            for key in ("t","object_x","object_y","object_z","robot_contacts","ground_contacts","bilateral"):
                np.testing.assert_allclose([float(r[key]) for r in a],[float(r[key]) for r in b],atol=1e-8,rtol=0)
        selected.append(dict(scene=cfg["scene_id"],success=outcome,path=dest.relative_to(out).as_posix(),
                             selection="first in original test ordering for this outcome"))
    (out/"selected_videos.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    print(json.dumps(selected),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=p.parse_args();render_examples(args.out,args.device)
