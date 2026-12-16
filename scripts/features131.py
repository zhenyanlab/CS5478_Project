"""Frozen V128 feature audit on expert windows. No policy optimization, no rollout."""
import sys,os,json,hashlib,time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'rl130'),str(here.parent/'fine120/probe'),str(here.parent/'forecast115')]
from train123 import NativePolicy,torch,np,digest,xy
from concurrent.futures import ThreadPoolExecutor

def read(p):return json.loads(p.read_bytes())

def batch(root,job):
    k,side,h=job
    file=root/'forecast115'/side/f'{k}.npz'
    assert digest(file)==h
    with np.load(file) as data,np.load(root/'native123'/file.name) as z:
        obs=data['obs'];audit=data['audit'];y=data['y'];u=data['u']
        np.testing.assert_array_equal(z['ids'],audit[:,0].astype(int))
        np.testing.assert_array_equal(z['centers'],xy(obs))
        low,hi=[z[key].cumsum(0,dtype=np.uint8) for key in ('low','tile')]
        sha=hashlib.sha256(low.tobytes()+hi.tobytes()).hexdigest()
        assert sha==str(z['checksum']) and len(low)==len(hi)==len(obs)
    f=j=0;windows=[];labels=[];meta=[]
    for row in audit:
        ident,n,ms=map(int,row[[0,1,6]])
        assert 0<=n*20-ms<20
        np.testing.assert_allclose(obs[f+8:f+7+n,27:34],u[j:j+n-1],atol=1e-6)
        for t in range(n):
            windows.append(np.arange(f+t,f+t+8))
            labels.append(j+t)
            meta.append([ident,t,ms-20*t,int(t>0 and u[j+t-1,6]<0<u[j+t,6])])
        f+=n+17;j+=n+10
    assert f==len(obs) and j==len(y)==len(u)
    return low,hi,obs,np.array(windows),np.array(meta),y[labels],u[labels],sha

@torch.inference_mode()
def main(root,model='branch128'):
    torch.set_num_threads(1);start=time.time()
    plan=root/'forecast115/plan.json'
    assert model in ('branch128','multi132','sequence133','lead134','choice135','scratch137','joint138','track139')
    pt=root/model/'catch.pt'
    expected='2df0ba28b394650dbac80edf58a2cef3cd14273b35831e735adccaf79d600814'
    if model in ('scratch137','joint138','track139'):
        info=read(pt.parent/'fit.json')
        assert info['source'] is None and info['initialization']=='random' and digest(pt)==info['weights']
    elif model=='branch128':assert digest(pt)==expected
    else:assert read(pt.parent/'fit.json')['source']==expected and digest(pt)==read(pt.parent/'fit.json')['weights']
    assert digest(plan)==read(pt.parent/'fit.json')['plan']
    net=NativePolicy().eval()
    net.load_state_dict(torch.jit.load(str(pt),map_location='cpu').state_dict(),strict=True)
    net.cuda()
    fields=['meta','y','expert','robot','z','h','act']
    records=[];checks=[]
    def image(a):return torch.from_numpy(a).cuda().permute(0,3,1,2).float()/255.
    with ThreadPoolExecutor(3) as pool:
        for i,(lo,hi,x,ix,meta,y,u,sha) in enumerate(pool.map(lambda job:batch(root,job),read(plan)['batches']),1):
            checks.append(sha)
            obs=torch.from_numpy(x[ix]).cuda()
            tick=torch.from_numpy(meta[:,1].copy()).cuda()
            a,b=net.frames(image(lo),image(hi))
            ids=torch.from_numpy(ix).cuda()
            marks,crop=a[ids],b[ids]
            move,jaw,z=net.decide(marks,crop,obs,tick)
            _,_,h=net.outputs(marks,obs,tick)
            act=torch.cat([move,torch.where(jaw[:,None]>=0,1.,-1.)],1)
            records.append((meta,y,u,x[ix],z.cpu().numpy(),h.cpu().numpy(),act.cpu().numpy()))
            if i%40==0 or i==1:print('features',i,round(time.time()-start,1),flush=True)
    cache=hashlib.sha256(''.join(checks).encode()).hexdigest()
    assert cache==read(root/'native16/fit.json')['cache_digest']
    items={k:np.concatenate(v) for k,v in zip(fields,zip(*records))}
    assert len(items['meta'])==59690 and all(np.isfinite(x).all() for x in items.values())
    assert digest(pt)==read(pt.parent/'fit.json')['weights']
    p=root/('audit131' if model=='branch128' else model)/'features.npz'
    if model!='branch128':
        with np.load(root/'audit131/features.npz') as old:
            for name in ('meta','expert','robot','y'):np.testing.assert_array_equal(items[name],old[name])
        items={k:items[k] for k in ('h','z','act','meta')}
    with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**items,plan=digest(plan),model=digest(pt),cache=cache)
    p.with_suffix('.part').replace(p)
    print('saved',digest(p),len(items['meta']),round(time.time()-start,1))
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
