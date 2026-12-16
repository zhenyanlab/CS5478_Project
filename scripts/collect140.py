"""Correct actual V139 failures from the training partition. Never increase the release count."""
import os,sys,json,time,io,csv,zipfile,hashlib,shutil
from pathlib import Path
import generate115 as expert
from generate115 import g,np,st
import eval123 as runner
from eval123 import e
from reinforce127 import restore
import encode109 as enc
from PIL import Image
from native123 import xy
from verify119 import read,sha
from diagnose112 import geometry
from audit138 import free_intervals

ROOT=Path('results/heavy61_delivery')
OUT=ROOT/'recover140_data'
LOG=Path('output/mt140')
WEIGHT=ROOT/'track139/catch.pt'
REF='4fc4afacab43fd8d2bea63aaab92a98a91bf15bfc5b5fd6876952ba07bcdf44e'

def select():
    p=read(ROOT/'forecast115/plan.json')
    assert sha(ROOT/'forecast115/plan.json')==read(ROOT/'track139/fit.json')['plan']
    held=set(p['validation'])
    ids=[109000000+k+i for k,side,_ in p['batches'] if side=='local' and k>=115001
         for i in range(25) if (109000000+k+i) not in held]
    assert len(set(ids))==len(ids)>2000
    return np.random.default_rng(140817).permutation(ids).tolist()

def init(lock):
    runner.setup(lock,WEIGHT)

def reference(snaps,t,arr):
    # Warm up without inserting any duplicate frames into the observation history.
    if e.sim.collector._renderer is None:
        sensor=e.sim.Sensor(camera=e.sim.FULL_ARM_CAMERA)
        b,u=snaps[t-70]
        sample=g.fork(b);g.mujoco.mj_forward(sample.model,sample.data)
        for _ in range(2):sensor.capture(sample,u)
        e.sim.collector._renderer=sensor.renderer
    model=e.sim.model
    images=[];obs=[]
    def observe(rgb,x,k):
        if k<=4:
            if k==0:
                images.extend(rgb)
                obs.extend(x)
            else:
                images.append(rgb[-1].copy());obs.append(x[-1].copy())
        return model(rgb,x,k)
    e.sim.model=observe
    try:status=e.closed_loop(snaps,t,arr)
    finally:e.sim.model=model
    return status,images,obs

def native_prefix(images,obs,j,commands):
    low=[];tiles=[];state=np.stack(obs[:8+j])
    for k in range(j):
        rgb=np.stack(images[k:k+8])
        np.testing.assert_array_equal(e.sim.model(rgb,state[k:k+8],k),commands[k])
    for frame,(x,y) in zip(images[:8+j],xy(state),strict=True):
        low.append(np.asarray(Image.fromarray(frame).reduce(16)))
        tiles.append(frame[y-48:y+48,x-48:x+48].copy())
    return dict(prefix_low=np.array(low),prefix_tile=np.array(tiles),prefix_state=state)

def handoff(initial,prefix):
    b=g.fork(initial)
    with g.recovery_opening(10):
        for cmd in prefix:st.step_legal(b,cmd)
    return b

def search(start,ct,t,actions,ident):
    # Use a random intervention step on the failed pursuit; if unsolved try
    # earlier decisions. No teleport, no original expert commands.
    rng=np.random.default_rng(ident+140)
    for j in range(min(len(actions)-1,int(rng.integers(1,5))),0,-1):
        prefix=actions[:j]
        b=handoff(start,prefix)
        if expert.w.pinch_distance(b)>.16:continue
        params=list(g.proposals(ident+j,False))
        for k,p in enumerate(params):
            _,first,reopen,final,look,gain,axis,match=p
            close=k%4
            re=close+1 if k%7==6 else None
            trial=(0,close,re,close+2,look,gain,axis,match)
            with g.recovery_opening(10):
                suffix=expert.w.trial(b,prefix[-1],trial)
            if suffix is None:continue
            command=np.vstack([prefix,suffix])
            result=expert.validate(start,ct,t,command)
            if result is None:continue
            a,post,stat,q,rec=result
            if len(a)<=j:continue
            np.testing.assert_array_equal(a[:j],prefix)
            np.testing.assert_array_equal(q[j],b.data.qpos)
            if np.allclose(a[j],actions[j],atol=1e-6):continue
            return j,result,geometry(b)

def collect(ident):
    path=OUT/'attempts'/f'{ident}.json'
    if path.exists():return read(path)
    snaps,t,arr,state=restore(ROOT,ident)
    start,prev=snaps[t]
    status,images,obs=reference(snaps,t,arr)
    m=arr['model_actions']
    row=dict(id=ident,state=state,model=REF,reference=status,commands=m.tolist(),accepted=False)
    if status['stable']:row['reason']='already_stable'
    elif status['caught'] and not status['ground']:row['reason']='no_ground'
    elif len(m)<2:row['reason']='no_time'
    else:
        found=search(start,arr['contacts'],t,m,ident)
        if found is None:row['reason']='unsolved'
        else:
            j,(a,p,stat,q,rec),geo=found
            with np.load(ROOT/'forecast115/raw'/f'{ident-109000000}.npz') as f:
                d={k:f[k] for k in ('x','R','warm','ap','spec','t','h','xyz','joints','velocity','state_sha','hist','pre')}
            d.update(cmd=a,post=p,free=stat['free_ms'],gap=stat['max_gap_mm'],closes=len(stat['close_ms']),
                     chase=q,takeover=j,**rec)
            assert len(p)==int(rec['outcome_ms'][0])//2
            d.update(native_prefix(images,obs,j,m))
            np.testing.assert_array_equal(arr['model_post'][:j*10],p[:j*10])
            out=OUT/'raw'/f'{ident}.npz'
            with out.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**d)
            out.with_suffix('.part').replace(out)
            row.update(accepted=True,takeover=j,reason='corrected',steps=len(a),before=geo,
                       catch_ms=2*len(p),first_correction=a[j].tolist(),raw_sha=sha(out))
    g.write(path,row)
    return row

def run(limit,count):
    assert sha(WEIGHT)==REF
    for name in ['attempts','raw','audit','native','clips']:(OUT/name).mkdir(exist_ok=True,parents=True)
    LOG.mkdir(exist_ok=True,parents=True)
    ids=select()[:limit]
    assert len(ids)==limit
    rows=[];start=time.monotonic()
    from collections import Counter
    jobs=[i for i in ids if not (OUT/'attempts'/f'{i}.json').exists()]
    if jobs:
        with g.mp.Pool(count,init,(g.mp.Lock(),)) as pool:
            for r in pool.imap(collect,jobs):
                rows.append(r)
                if len(rows)%20==0 or len(rows)==len(jobs):print(len(rows),Counter(x['reason'] for x in rows),round(time.monotonic()-start,1),flush=True)
    rows=[read(OUT/'attempts'/f'{i}.json') for i in ids]
    assert [r['id'] for r in rows]==ids and len(set(r['state'] for r in rows))==limit
    assert all(r['model']==REF for r in rows)
    g.write(LOG/f'attempts-{limit}.json',rows)
    print('total',Counter(x['reason'] for x in rows))

if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
