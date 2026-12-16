"""Conditional jaw timing targets from training/validation replay only."""
import os,sys,time,json,hashlib,multiprocessing as mp
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'fine120/probe'),str(here.parent/'forecast115')]
import numpy as np
import generate109 as g,eval111 as e

def init(lock):g.st.init(lock)

def schedule(jaw,t,h):
    assert 0<=t<len(jaw) and h in (1,2,3)
    if t+h>=len(jaw):return None
    return tuple(jaw[:t])+(-1,)*h+(1,)*(len(jaw)-t-h)

def stable(rows):
    return all(c[3] and not c[1] for c in rows[:501])

def attempt(start,ct,t,actions,close,original):
    n=len(actions)-50
    cmd,post=e.rollout(start,lambda b,j:actions[j],n+5)
    ms=2*len(post)
    if original is not None:
        np.testing.assert_array_equal(post,original['post'])
        np.testing.assert_array_equal(cmd,original['cmd'])
    if len(cmd)<=close or not post[-1,3] or post[-1,1]:return 0,ms,0,0,0.
    status=e.score(start,cmd,post,ct,t)
    if not status['active']:return 0,ms,0,0,0.
    b,held,gap=e.replay(start,cmd,post)
    free=status['free_ms']
    if gap<1 or free<20:return 0,ms,0,free,gap
    def watch(s):held.append(e.fast_contact(s))
    j=len(cmd);anchor=None
    while len(held)<501 and stable(held[-10:]):
        if j<len(actions):u=actions[j]
        else:
            if anchor is None:anchor=b.data.xpos[b.ids.hand_body].copy()
            u=e.carry(b,anchor)
        g.st.step_legal(b,u,after_substep=watch)
        j+=1
    if original is not None:np.testing.assert_array_equal(held[:501],original['outcome_contacts'])
    good=next((k for k,c in enumerate(held[:501]) if not c[3] or c[1]),min(len(held),501))
    return int(good==501),ms,good,free,gap

def label(d,ident):
    t=int(d['t'])
    start,hist,pre=g.prefix(d['x'],d['R'],d['warm'],d['ap'],json.loads(str(d['spec'])),t)
    assert np.array_equal(pre,d['pre']) and np.array_equal(hist,d['hist'])
    assert hashlib.sha256(np.r_[start.data.qpos,start.data.qvel].tobytes()).hexdigest()==str(d['state_sha'])
    actions=np.vstack([d['cmd'],d['outcome_actions']])
    n=len(d['cmd']);jaw=tuple(d['cmd'][:,6].astype(int))
    assert len(actions)==n+50 and np.all(actions[n:,6]==1) and jaw[-1]==1
    rows=[];audit=[];cache={}
    for tick in range(n):
        row=[ident,tick,2*len(d['post'])-20*tick]
        for h in (1,2,3):
            key=schedule(jaw,tick,h)
            if key is None:row.append(-1);continue
            if key not in cache:
                actions[:n,6]=key
                result=attempt(start,pre[-t:],t,actions,tick+h,d if key==jaw else None)
                cache[key]=result[0]
                audit.append([ident,tick,h,int(key==jaw),*result])
            row.append(cache[key])
        rows.append(row)
    assert cache.get(jaw)==1,(ident,jaw,audit)
    return rows,audit

def save(path,**data):
    with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,**data)
    path.with_suffix('.tmp').replace(path)

def batch(job):
    root,k,out,sha=job
    dest=out/f'{k}.npz'
    if dest.exists():
        with np.load(dest) as z:assert str(z['sha'])==sha
        return k
    src=root/('wrist114' if k<115001 else 'forecast115')/'raw'
    rows=[];audit=[]
    for i in range(k,k+25):
        with np.load(src/f'{i}.npz') as z:
            x,a=label(dict(z),109000000+i)
        rows.extend(x);audit.extend(a)
    save(dest,rows=np.asarray(rows,np.int32),audit=np.asarray(audit),sha=sha)
    return k

def main(root,side,count):
    plan=json.loads((root/'forecast115/plan.json').read_bytes())
    out=root/'labels134'/side
    out.mkdir(exist_ok=True,parents=True)
    sha=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    jobs=[(root,k,out,sha) for k,where,h in plan['batches'] if where==side]
    start=time.time()
    with mp.Pool(count,init,(mp.Lock(),)) as pool:
        for i,key in enumerate(pool.imap_unordered(batch,jobs),1):
            if i==1 or i%10==0 or i==len(jobs):print(side,i,len(jobs),key,round(time.time()-start,1),flush=True)
    rows=[];audit=[]
    for _,k,_,_ in jobs:
        with np.load(out/f'{k}.npz') as z:rows.append(z['rows']);audit.append(z['audit'])
    rows=np.vstack(rows);audit=np.vstack(audit)
    assert audit[:,3].sum()==25*len(jobs)
    save(out.parent/f'{side}.npz',rows=rows,audit=audit,sha=sha)
    print(side,rows.shape,audit.shape,(rows[:,3:]==1).sum(0),time.time()-start)

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
