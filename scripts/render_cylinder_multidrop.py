import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from models.cylinder_fusion_policy import load_cylinder_fusion_policy
from training.cylinder_multidrop import run

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--seed',type=int,default=20261331);p.add_argument('--count',type=int,default=5)
    p.add_argument('--device',default='cuda');p.add_argument('--no-render',action='store_true');p.add_argument('--pickup-only',action='store_true')
    a=p.parse_args();torch.set_num_threads(1)
    policy=None if a.pickup_only else load_cylinder_fusion_policy(a.checkpoint,a.device)[1]
    run(a.out,policy,seed=a.seed,count=a.count,render=not a.no_render,pickup_only=a.pickup_only)
