"""Compare the two render-state preparation methods at identical saved timestamps."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_trigger_expert import FULL_ARM_CAMERA, camera, fork, hold_action, mp, prefix, recovery_opening, st, write
from training.cylinder_fusion import project_point


def sample(job):
    scenes,dataset,record=job
    name=record["name"]
    _,snaps,_,_,_,_,_=prefix(scenes/"train"/str(record["group"]),history=True)
    with np.load(dataset/"data"/(name+".npz")) as z:
        tick=int(z["trigger_tick"])
        commands=z["y"]
        times=z["times"]
    with np.load(dataset/"labels"/(name+".npz")) as z:
        truth=z["physical"][:,6:9].astype(float)
    sim=snaps[tick][0]
    scene=camera(sim,FULL_ARM_CAMERA)
    errors=[]
    def compare(s):
        i=len(errors)
        assert abs(times[i]-s.data.time)<1e-8
        obj=s.ids.object_geom
        raw=s.data.geom_xpos[obj].copy()
        refreshed=fork(s)
        mujoco.mj_forward(refreshed.model,refreshed.data)
        points=np.stack([raw,refreshed.data.geom_xpos[obj],truth[i]])
        uv=np.stack([project_point(scene,p,256,256) for p in points])
        assert np.isfinite(uv).all()
        errors.append(np.r_[1000*np.linalg.norm(points[:2]-points[2],axis=1),
                            np.linalg.norm(uv[:2]-uv[2],axis=1)])
    for t in range(tick-70,tick,10):
        compare(snaps[t][0])
    with recovery_opening(10):
        for u in commands:
            compare(sim)
            a=hold_action(1)
            a[[0,1,2,6]]=u
            st.step_legal(sim,a)
    assert len(errors)==len(truth)
    return errors


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("scenes","dataset","out"):p.add_argument(key,type=Path)
    args=p.parse_args()
    records=json.loads((args.dataset/"acceptance.json").read_text())["records"]
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        errors=np.concatenate(pool.map(sample,[(args.scenes,args.dataset,r) for r in records]))
    fields=["raw_mm","refreshed_mm","raw_px","refreshed_px"]
    stats={k:{q:float(v) for q,v in zip(("median","p95","max"),np.percentile(col,[50,95,100]))}
           for k,col in zip(fields,errors.T)}
    report=dict(episodes=len(records),frames=len(errors),cylinder_center_alignment=stats)
    write(args.out,report)
    print(report)
