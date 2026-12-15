"""Re-render exactly at the next ten causal control ticks after a catch."""
import sys,time,json,hashlib,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(root/'round110'),str(root/'stable109')]
from prep110 import g,transport,table,ObservableObsState,observation,np,pool,digest
import encode109

HOLD=10
def offset(n,ms):
    delta=20*n-ms
    if not (0<=delta<20 and delta%2==0):raise ValueError('catch out of phase')
    return delta

def init(lock):
    global ctx
    with lock:ctx=encode109.create()

def replay(d,row,cmd):
    t=int(d['t']);a=d['cmd'];n=len(a)
    assert n==int(row[8])
    wait=offset(n,int(row[7]))
    assert int(row[7])==2*len(d['post'])
    targets=d['outcome_actions'][:HOLD]
    assert np.all(targets[:,6]==1) and not targets[:,3:6].any()
    lines=[x for x in table(cmd)[1:] if 0<=int(x[2])<20*(n+HOLD)]
    assert [int(x[2]) for x in lines]==list(range(0,20*(n+HOLD),20))
    control=np.array([x[4:] for x in lines],np.float32)
    np.testing.assert_array_equal(control,np.vstack([a,targets]))
    if 'x' in d:
        s,q,c=g.prefix(d['x'],d['R'],d['warm'],d['ap'],json.loads(str(d['spec'])),t)
        assert np.array_equal(d['hist'],q) and np.array_equal(d['pre'],c)
    else:s=transport(int(str(d['seed'])))[0][t][0]
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==row[23]
    hist=ObservableObsState(.02)
    k=-len(d['post'])
    def verify(b):
        nonlocal k
        k+=1
        if k>=0:
            assert np.array_equal(g.fast_contact(b),d['outcome_contacts'][k])
            if k%10==0:assert np.array_equal(b.data.qpos,d['outcome_qpos'][k//10])
    with g.recovery_opening(10):
        for j,u in enumerate(control[:n]):
            assert np.array_equal(s.data.qpos,d['chase'][j])
            if j==n-1:observation(s,control[j-1] if j else d['ap'][(t-1)//10],hist)
            g.st.step_legal(s,u,after_substep=verify)
    obs=[];imgs=[]
    for j,u in enumerate(control[n:]):
        assert k*2==wait+20*j
        b=g.fork(s)
        obs.append(observation(b,control[n+j-1],hist))
        imgs.append(encode109.render(ctx,b.data.qpos))
        g.st.step_legal(s,u,after_substep=verify)
    assert k==100+wait//2
    x=np.stack(obs)
    assert x.shape==(10,54) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:,27:34],control[n-1:-1])
    return np.stack(imgs),x,targets[:,[0,1,2,6]],wait

def batch(job):
    out,i=job;src=out.parent/'stable109'
    path=out/'parts'/f'{i}.npz'
    if path.exists():return i
    obs=[];acts=[];images=[];offsets=[];ids=[];sha=[]
    with zipfile.ZipFile(src/'chunks'/f'{i}.zip') as z:
        for r in json.loads(z.read('records.json'))['rows']:
            key=int(r[0])-109000000
            with np.load(src/'raw'/f'{key}.npz') as d:
                try:rgb,x,y,wait=replay(dict(d),r,z.read(r[22]))
                except Exception as e:raise RuntimeError(key) from e
            assert key==i+len(ids)
            if key==10038:np.savez(out/'sample.npz',rgb=rgb[None,-8:],state=x[None,-8:],step=np.array([int(r[8])+9]))
            obs.append(x);acts.append(y);images.append(pool(rgb));offsets.append(wait);ids.append(key);sha.append(r[23])
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,ids=ids,sha=sha,wait=offsets,x=obs,u=acts,rgb=images)
    path.with_suffix('.tmp').replace(path)
    return i

def main(out,side,workers,limit):
    (out/'parts').mkdir(exist_ok=True,parents=True)
    starts=list(range(10038,14038,25)) if side=='local' else [10001,10026,*range(14038,20038,25)]
    if limit:starts=starts[:limit]
    tm=time.time()
    with g.mp.Pool(workers,init,(g.mp.Lock(),)) as p:
        for j,i in enumerate(p.imap_unordered(batch,[(out,i) for i in starts]),1):
            if j%10==0 or j in (1,len(starts)):print(j,len(starts),i,round(time.time()-tm,1),flush=True)
    if side=='local' and not limit:
        with zipfile.ZipFile(out/'local.zip','w') as z:
            for i in starts:z.write(out/'parts'/f'{i}.npz',f'{i}.npz')
        print(digest(out/'local.zip'),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
