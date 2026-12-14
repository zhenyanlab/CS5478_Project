"""Replay source-machine MuJoCo commands and export synchronized 3D labels only."""
import argparse
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import mujoco

from collect_random_positions import fork,restore,recovery_opening,fast_contact,mp,st,save_npz
from pack_position_data import read


def truth(sim):
    # Compute kinematics at the observation instant, not from the previous substep.
    sample=fork(sim)
    m,d,ids=sample.model,sample.data,sample.ids
    mujoco.mj_fwdPosition(m,d)
    hand=d.xpos[ids.hand_body]+.103*d.xmat[ids.hand_body].reshape(3,3)[:,2]
    point=d.xpos[ids.object_body]
    jac=np.empty((3,m.nv))
    mujoco.mj_jac(m,d,jac,None,point,ids.object_body)
    return hand,np.r_[point-hand,jac@d.qvel]


@lru_cache(2)
def archive(path):
    return ZipFile(path)


def replay(job):
    source,base,row=job
    g=row["group"]
    s,_,_=restore(source/"train"/str(g))
    z=archive(base/row["shard"])
    with np.load(BytesIO(z.read(f"demos/{g}.npz"))) as d:
        assert int(d["group"])==g and int(d["grams"])==80
        for u in d["pre"]:
            st.step_legal(s,u)
        st.launch_ball(s,**row["strike"])
        assert np.isclose(s.model.body_mass[s.ball_body],.08)
        snap=[];tick=int(d["release_tick"]);observed=[]
        def monitor(b):
            observed.append(fast_contact(b))
            if len(observed)==tick:
                snap.append(fork(b))
        for a in d["approach"]:
            st.step_legal(s,a,after_substep=monitor)
            if snap:
                break
        np.testing.assert_array_equal(observed,d["contacts"][:len(observed)])
        b=snap[0]
        np.testing.assert_array_equal(b.data.qpos,d["release_qpos"])
        np.testing.assert_array_equal(b.data.qvel,d["release_qvel"])
        robot=d["robot"];action=d["actions"];post=d["post"]
        labels=[];trace=[]
        with recovery_opening(10):
            for i,u in enumerate(action):
                hand,target=truth(b)
                np.testing.assert_allclose(hand,robot[i,-1,-6:-3],atol=1e-6,rtol=0)
                labels.append(target)
                st.step_legal(b,u,after_substep=lambda sim:trace.append(fast_contact(sim)))
        np.testing.assert_array_equal(trace[:len(post)],post)
    return g,np.stack(labels)


def run(out,side,workers):
    parent=out.parent
    data=parent/"random_positions92"
    if side=="remote":
        base=data/"verified"
        source=Path(read(data/"plan.json")["source"])
    else:
        base=data
        source=parent.parent/"random_positions92_work"
    ids=read(parent/"active93"/"split.json")
    train=set(ids["train"]);valid=set(ids["validation"])
    rows=[r for r in read(base/"strict_training.json") if
          r["shard"].startswith("remote_")== (side=="remote") and r["group"] in (train|valid)]
    out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(workers,st.init,(mp.Lock(),)) as pool:
        for kind,selected in (("validation",valid),("train",train)):
            jobs=[(source,base,r) for r in rows if r["group"] in selected]
            if not jobs:
                continue
            for j in range(0,len(jobs),512):
                file=out/f"{side}_{kind}_{j:05}.npz"
                if file.exists():
                    continue
                result=pool.map(replay,jobs[j:j+512],chunksize=2)
                groups=np.concatenate([np.full(len(v),g) for g,v in result])
                ticks=np.concatenate([np.arange(len(v)) for g,v in result])
                labels=np.concatenate([v for g,v in result]).astype(np.float32)
                assert np.isfinite(labels).all()
                save_npz(file,groups=groups,ticks=ticks,truth=labels)
                print(file.name,len(result),len(groups),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("side",choices=("local","remote"))
    parser.add_argument("--workers",type=int,default=12)
    a=parser.parse_args()
    run(a.out,a.side,a.workers)
