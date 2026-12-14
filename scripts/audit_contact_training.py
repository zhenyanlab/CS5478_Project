"""Recreate each published observation and execute its serialized actions in MuJoCo."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import mujoco
import numpy as np

from check_horizontal_direction import horizontal_speed
from contact_trigger_expert import (FULL_ARM_CAMERA, WholeHistory256, camera, consecutive_free, fork,
                                   hold_action, mp, prefix, quantities, recovery_opening, save_npz, sequence, st, write)
from moving_dataset import rescue


def audit(job):
    root,dataset,name=job
    group=int(name.split("_")[1])
    ends,snaps,observed,_,_,_,_=prefix(root/"train"/str(group),history=True)
    frames,ix,h,y,_,_,_=sequence(dataset,name)
    with np.load(dataset/"data"/(name+".npz")) as data:
        mode=str(data["trigger"])
        tick=int(data["trigger_tick"])
        times=data["times"]
        saved_free=int(data["timesteps_free"])
    with np.load(dataset/"labels"/(name+".npz")) as data:
        expected=data["physical"]
        masks=data["red_in_view"]
    assert mode in ("immediate","delayed") and tick==ends[int(mode=="delayed")]
    sim,previous,_=snaps[tick]
    commands=np.zeros((len(y),7),np.float32)
    commands[:,[0,1,2,6]]=y[:,0]
    with recovery_opening(10):
        ok,actual,monitor=rescue(fork(sim),lambda s,j:commands[j] if j<len(commands) else hold_action(1))
    np.testing.assert_array_equal(actual,commands)
    trace=np.asarray(monitor.rows)
    free=consecutive_free(observed[:tick][::-1])+consecutive_free(trace)
    assert free==saved_free and free>=10 and ok and trace[-6000:,3].all() and not trace[:,1].any()
    sensor=WholeHistory256(camera=FULL_ARM_CAMERA)
    scene=camera(sim,FULL_ARM_CAMERA)
    speed=horizontal_speed(scene,expected[7,6:9],expected[7,9:12])
    states=np.concatenate([h[0,:,:48],h[1:,-1,:48]])
    rgb_errors=[]
    def check(i,s,prev,launched):
        snapshot=fork(s)
        mujoco.mj_forward(snapshot.model,snapshot.data)
        sensor.capture(snapshot,prev)
        delta=np.abs(frames[i].astype(np.int16)-sensor.frames[-1])
        rgb_errors.append((int(delta.max()),int(np.count_nonzero(delta))))
        # Allow rounding of edge pixels on rerender, while requiring identical
        # robot measurements, physical supervision, commands and simulation time.
        assert delta.max()<=2 and np.count_nonzero(delta)<.001*delta.size
        np.testing.assert_array_equal(states[i],sensor.proprio[-1])
        assert abs(snapshot.data.time-times[i])<1e-8
        geom,visible=quantities(snapshot,scene,launched)
        np.testing.assert_array_equal(expected[i],geom.astype(np.float32))
        assert bool(masks[i])==visible
    try:
        for i,t in enumerate(range(tick-70,tick,10)):
            check(i,*snaps[t])
        with recovery_opening(10):
            for j,cmd in enumerate(commands):
                check(j+7,sim,previous,True)
                st.step_legal(sim,cmd)
                previous=cmd
    finally:
        sensor.close()
    save_npz(dataset/"contact_traces"/(name+".npz"),dt_seconds=.002,trigger_tick=tick,
             nominal_until_trigger=observed[:tick],recovery=trace)
    return dict(name=name,group=group,mode=mode,windows=len(ix),frames=len(frames),
                free_ms=2*free,screen_velocity_px_s=speed,verified_hold_seconds=12,
                max_rgb_delta=max(e[0] for e in rgb_errors),
                changed_rgb_values=sum(e[1] for e in rgb_errors))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    out=args.out
    dataset=out/"dataset"
    runs={p:json.loads((out/p).read_text()) for p in ("manifest_train.json","random48_train.json",
          "extra128_train.json","test_groups_test.json","fresh24_test.json")}
    rows=[row for run in runs.values() for row in run["rows"]]
    training=[row for row in rows if "name" in row]
    names={r["name"] for r in training}
    assert names and len(names)==len(training)
    assert {r["group"] for r in training}.isdisjoint(r["group"] for r in rows if r["split"]=="test")
    for r in training:
        assert r["split"]=="train" and r["results"][r["mode"]]["passive_fell"]
    for d in ("data","labels"):
        assert {f.stem for f in (dataset/d).glob("*.npz")}==names
    (dataset/"contact_traces").mkdir(exist_ok=True)
    with mp.Pool(3,st.init,(mp.Lock(),)) as pool:
        episodes=pool.map(audit,[(args.root,dataset,n) for n in sorted(names)])
    report=dict(episodes=len(episodes),windows=sum(r["windows"] for r in episodes),
                frames=sum(r["frames"] for r in episodes),records=episodes,
                experiments={k:dict(n=v["n"],stats=v["stats"]) for k,v in runs.items()})
    write(dataset/"acceptance.json",report)
    archive=out/"expert_training.zip"
    with ZipFile(archive.with_suffix(".partial.zip"),"w",compression=ZIP_DEFLATED) as z:
        for f in sorted(dataset.rglob("*")):
            if f.is_file():z.write(f,f.relative_to(dataset))
    archive.with_suffix(".partial.zip").replace(archive)
    with ZipFile(archive) as z:assert z.testzip() is None
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    print(report["episodes"],report["windows"],report["frames"],digest,flush=True)
