"""Compare exported training observations to the online sensor on the same states."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_trigger_expert import fork, hold_action, mp, prefix, st, write
from natural_impacts import FULL_ARM_CAMERA
from post_loss import recovery_opening
from relational61 import Sensor, sequence


def compare(job):
    scenes,record=job
    dataset=scenes/"dataset"
    frames,indices,state,y,*_=sequence(dataset,record["name"])
    with np.load(dataset/"data"/(record["name"]+".npz")) as z:
        tick=int(z["trigger_tick"])
        np.testing.assert_allclose(np.diff(z["times"]),.02,rtol=0,atol=1e-8)
    ends,snaps,*_=prefix(scenes/"train"/str(record["group"]),history=True)
    assert tick==ends[record["mode"]=="delayed"]
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    def capture(s,prev):
        sample=fork(s)
        mujoco.mj_forward(sample.model,sample.data)
        sensor.capture(sample,prev)
    max_rgb=0
    max_state=0.
    checks=0
    try:
        for t in range(tick-70,tick,10):capture(*snaps[t][:2])
        sim,prev,_=snaps[tick]
        sim=fork(sim)
        with recovery_opening(10):
            for j in range(len(indices)):
                capture(sim,prev)
                obs=sensor.features(record=False)
                assert obs["images"].shape==(8,256,256,3) and obs["proprio"].shape==(8,54)
                rgb_delta=np.abs(obs["images"].astype(np.int16)-frames[indices[j]])
                max_rgb=max(max_rgb,int(rgb_delta.max()))
                max_state=max(max_state,float(np.abs(obs["proprio"]-state[j]).max()))
                checks+=1
                prev=hold_action(1)
                prev[[0,1,2,6]]=y[j,0]
                st.step_legal(sim,prev)
    finally:
        sensor.close()
    return dict(group=record["group"],windows=checks,max_rgb=max_rgb,max_state=max_state)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scenes",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads((a.scenes/"dataset/acceptance.json").read_text())["records"]
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(compare,[(a.scenes,s) for s in r])
    write(a.output,rows)
    print(len(rows),sum(v["windows"] for v in rows),max(v["max_rgb"] for v in rows),max(v["max_state"] for v in rows))
