"""Sequential wall-time budget benchmark; does not inject latency into dynamics."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from training.cylinder_fusion import CylinderFusionHistory
from training.sphere_rescue import SPHERE_CAMERA
from envs.simulation.sphere_drop_scene import make_cylinder_sim
from data_generation.oracles.plan_c.future_trajectory import install_near_end_grasp,settle_grasp,hold_action
from envs.step_legal import step_legal
from models.cylinder_fusion_policy import load_cylinder_fusion_policy


def run(checkpoint,out,device='cuda',count=100):
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(1)
    sim,_=make_cylinder_sim();install_near_end_grasp(sim,z=.67,axial_offset=0.,open_grip=.016);settle_grasp(sim)
    sensor=CylinderFusionHistory(camera=SPHERE_CAMERA)
    _,predict,_=load_cylinder_fusion_policy(checkpoint,device)
    command=hold_action(1);rows=[]
    try:
        for i in range(count+20):
            t0=time.perf_counter();sensor.capture(sim,command);t1=time.perf_counter()
            if len(sensor.frames)==8:
                features=sensor.features(record=False);t2=time.perf_counter()
                prediction=predict(features);t3=time.perf_counter()
                assert np.isfinite(prediction).all()
                # Timing is measured while safely holding a simulated cylinder;
                # predicted commands are not executed in this throughput test.
                if i>=20:rows.append(dict(capture_and_preprocess_ms=(t1-t0)*1000,window_pack_ms=(t2-t1)*1000,
                    predict_and_cpu_transfer_ms=(t3-t2)*1000,total_perception_policy_ms=(t3-t0)*1000))
            step_legal(sim,command)
    finally:sensor.close()
    stats={key:dict(p50=float(np.percentile([r[key] for r in rows],50)),p95=float(np.percentile([r[key] for r in rows],95)),
        maximum=float(max(r[key] for r in rows))) for key in rows[0]}
    result=dict(device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,samples=len(rows),statistics=stats,
        over_20ms=sum(r['total_perception_policy_ms']>20 for r in rows),raw=rows,
        scope='render+RGB segmentation+crop+robot observation+window packing+network+CPU result. Excludes physical camera exposure/transport, actuator communication, and servo computation. Not a latency-injected success test.')
    out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='raw'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--count',type=int,default=100)
    a=p.parse_args();run(a.checkpoint,a.out,a.device,a.count)
