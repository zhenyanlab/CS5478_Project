"""Paired closed-loop runs using only the exported file for model inference."""
import os,sys,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(Path(__file__).resolve().parent.parent/'check104')]
import numpy as np
from predict105 import Catch
from diagnose104 import replay
from evaluate_active_catch import (init,mp,history,score,rollout,fork,save_npz,collector,mujoco,Sensor,FULL_ARM_CAMERA)
from pack_position_data import read,write,digest

def setup(lock,weights):
    global model
    init(lock)
    model=Catch(weights)

def run(snaps,tick):
    sensor=Sensor(camera=FULL_ARM_CAMERA)
    sensor.renderer=collector._renderer
    def capture(s,u):
        b=fork(s)
        mujoco.mj_forward(b.model,b.data)
        sensor.capture(b,u)
        collector._renderer=sensor.renderer
    for t in range(tick-70,tick,10):capture(*snaps[t])
    start,prev=snaps[tick]
    def control(s,j):
        nonlocal prev
        capture(s,prev)
        obs=sensor.features(record=False)
        a=model(obs['images'],obs['proprio'],j)
        prev=np.zeros(7)
        prev[:3]=a[:3];prev[6]=a[3]
        return prev
    return rollout(start,control)

def case(job):
    out,root,row=job
    i=row['index']
    path=out.parent/'check104/cases'/f'{i}.npz'
    assert digest(path)==row['sha256'] and row['accepted']
    with np.load(path) as d:
        ct=d['contacts'];t=int(d['release_tick'])
        snaps=history(root/'train'/str(row['group']),d['pre'],d['approach'],row['strike'],ct,t)
        start=snaps[t][0]
        np.testing.assert_array_equal(start.data.qpos,d['release_qpos'])
        np.testing.assert_array_equal(start.data.qvel,d['release_qvel'])
    a,p=run(snaps,t)
    result=score(start,a,p,ct,t)
    ac,pc=rollout(start,lambda b,j:a[j])
    np.testing.assert_array_equal(a,ac);np.testing.assert_array_equal(p,pc)
    arrays=dict(actions=a,post=p)
    r=dict(index=i,group=row['group'],previous=row['results']['anchored']['active_stable'],
           crossing=row['actual_crossing'],caught=result['caught'],active=result['active'],
           active_stable=False,ms=result['ms'])
    if r['caught']:
        m=replay(start,a,p,arrays,'')
        r.update(metrics=m,active_stable=r['active'] and m['stable'])
    save_npz(out/'cases'/f'{i}.npz',**arrays)
    return r

def evaluate(out,workers):
    old=out.parent/'check104'
    root=Path(read(old/'plan.json')['source'])
    rows=read(old/'results.json')['rows']
    assert len(rows)==576 and len({r['group'] for r in rows})==144
    weights=out/'catch.pt'
    sha=digest(weights)
    (out/'cases').mkdir(exist_ok=True)
    t=time.time();done=[]
    with mp.Pool(workers,setup,(mp.Lock(),weights)) as pool:
        for r in pool.imap(case,[(out,root,r) for r in rows],chunksize=2):
            done.append(r)
            if len(done)%96==0:print(len(done),round(time.time()-t,1),flush=True)
    assert sha==digest(weights)
    counts={k:sum(int(r[k]) for r in done) for k in ['previous','caught','active','active_stable']}
    counts.update(gain=sum(r['active_stable'] and not r['previous'] for r in done),
                  loss=sum(r['previous'] and not r['active_stable'] for r in done))
    write(out/'evaluation.json',dict(weights=sha,source=digest(old/'results.json'),summary=counts,rows=done))
    print(counts,flush=True)
if __name__=='__main__':evaluate(Path(sys.argv[1]),int(sys.argv[2]))
