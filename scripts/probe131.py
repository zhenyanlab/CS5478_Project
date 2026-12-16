"""Join physics replay to frozen features and fit disposable ridge readouts on train only."""
from pathlib import Path
import os,json,csv,io,zipfile,hashlib
os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
import numpy as np

ROOT=Path('results/heavy61_delivery')
OUT=Path('output/audit131')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())

def ridge(x,y,train):
    # Fixed penalty. No test-dependent hyperparameters or normalization.
    x=x.astype(float)
    center=x[train].mean(0);scale=x[train].std(0).clip(1e-5)
    x=(x-center)/scale
    a=x[train];b=y[train]
    mu=b.mean(0)
    W=np.linalg.solve(a.T@a+.001*len(a)*np.eye(a.shape[1]),a.T@(b-mu))
    return x[~train]@W+mu

def measure(estimate,truth):
    def norm(x):return np.linalg.norm(x,axis=-1)
    def unit(x):return x/np.maximum(norm(x)[...,None],1e-12)
    def radial(x):
        a=unit(x[:,12:15])
        return x[:,:3]-a*(x[:,:3]*a).sum(1,keepdims=True)
    a,b=[unit(m[:,12:24].reshape(-1,4,3)) for m in (estimate,truth)]
    angle=np.degrees(np.arccos(np.abs((a*b).sum(-1)).clip(0,1)))
    pos=1000*norm((estimate[:,:12]-truth[:,:12]).reshape(-1,4,3))
    return np.c_[pos,angle,norm(estimate[:,24:]-truth[:,24:]),1000*norm(radial(estimate)-radial(truth))]

def join(root,out):
    src=root/'forecast115';base=root/'audit131'
    plan=read(src/'plan.json')
    assert plan['index']==sha(src/'index.csv')
    with (src/'index.csv').open(encoding='utf-8-sig') as f:idx=list(csv.reader(f))[1:]
    assert len(idx)==10500 and all(len(set(r[j] for r in idx))==10500 for j in (0,23,24))
    assert set(plan['validation'])=={int(r[0]) for r in idx if r[26]=='验证'}
    assert all(float(r[28])>=1 and int(r[5])>=20 and int(r[13])==80 for r in idx)
    by_id={int(r[0]):r for r in idx}
    assert sha(base/'features.npz') in (out/'features.log').read_text(encoding='utf8')
    with np.load(base/'features.npz') as raw:d=dict(raw)
    assert str(d['model'])==sha(root/'branch128/catch.pt')==read(root/'branch128/fit.json')['weights']
    assert str(d['cache'])==read(root/'native16/fit.json')['cache_digest']
    assert str(d['plan'])==sha(src/'plan.json')==read(root/'branch128/fit.json')['plan']
    blocks=[];current=[]
    for side in ('local','prepared'):
        path=base/(side+'.zip')
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist())==sum(s==side for _,s,_ in plan['batches'])
            for k,s,h in plan['batches']:
                if s!=side:continue
                with np.load(io.BytesIO(z.read(f'{k}.npz'))) as data:
                    assert str(data['source'])==h
                    blocks.append((k,data['errors'],data['current']))
    batch={k:(err,xyz) for k,err,xyz in blocks}
    all_err=[];at=0
    for k,_,_ in plan['batches']:
        err,xyz=batch[k]
        assert len(xyz)==sum(err[:,1])
        for row in err:
            ident,n=map(int,row[:2]);m=d['meta'][at:at+n];idxrow=by_id[ident]
            assert int(idxrow[8])==n and np.all(m[:,0]==ident) and np.array_equal(m[:,1],np.arange(n))
            assert np.array_equal(m[:,2],int(idxrow[7])-20*np.arange(n))
            at+=n
        current.append(xyz);all_err.extend(err)
    errors=np.array(all_err)
    assert len(set(errors[:,0]))==len(errors)==10500 and at==len(d['meta'])==59690
    d['current']=np.vstack(current)
    with (out/'replayed.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('id split steps obs_max position_m axis_vector velocity_mps current_axis omega_radps skew gap_mm'.split())
        for row in errors:
            r=by_id[int(row[0])];w.writerow([r[0],r[26],int(row[1]),*row[2:],r[28]])
    return d,plan,errors[:,2:].max(0)

def run():
    d,plan,maximum=join(ROOT,OUT)
    meta=d['meta'];y=d['y'];robot=d['robot'].reshape(len(y),-1)
    train=~np.isin(meta[:,0],plan['validation'])
    assert len(set(meta[train,0]))==10000 and train.sum()==56916
    truth=np.c_[d['current'],y[:,:9],y[:,21:24],y[:,9:18],y[:,18:21]]
    features=np.c_[d['h'],d['z']]
    sensor=np.c_[robot,meta[:,1]]
    modes={'state':sensor,'latent':features,'combined':np.c_[sensor,features]}
    ids,tick,remaining,closing=meta[~train].T
    act=d['act'][~train];teacher=d['expert'][~train]
    agree=act[:,6]==teacher[:,6]
    stats=dict(steps=len(y),validation=len(ids),maximum=maximum.tolist(),action=float(agree.mean()),
               after=[int((meta[train,2]<=ms).sum()) for ms in (20,40,60)],model=str(d['model']))
    labels=['xyz0','xyz20','xyz40','xyz60','axis0','axis20','axis40','axis60','speed','radial']
    with (OUT/'probe.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['method','id','tick','ms_to_catch','expert_close','grip_agree',*labels])
        for key,x in modes.items():
            pred=ridge(x,truth,train)
            err=measure(pred,truth[~train])
            assert err.shape==(2774,10) and np.isfinite(err).all()
            for i,row in enumerate(err):
                w.writerow([key,ids[i],tick[i],remaining[i],closing[i],int(agree[i]),*row])
            stats[key]={}
            for name,mask in dict(all=tick>=0,first=tick==0,close=closing==1,before60=remaining>60,
                                  final=remaining<=20).items():
                a=err[mask]
                stats[key][name]=dict(n=int(mask.sum()),agreement=float(agree[mask].mean()),
                        mean=a.mean(0).tolist(),median=np.median(a,axis=0).tolist(),p90=np.percentile(a,90,axis=0).tolist())
            print(key,'mean',err.mean(0).round(3),'first',stats[key]['first']['n'],flush=True)
    stats['cutoff']=[]
    for i,ms in enumerate((20,40,60),1):
        # Validation examples and the regularization coefficient stay unchanged.
        # Remove the horizon at and after first bilateral contact in the diagnostic fit.
        pre=meta[:,2]>ms
        active=pre&train
        held=pre&~train
        both=active|held
        ref=ridge(features,truth,train)
        filtered=ridge(features[both],truth[both],train[both])
        assert np.array_equal(meta[both][~train[both]],meta[held])
        a=measure(ref[remaining>ms],truth[held]);b=measure(filtered,truth[held])
        stats['cutoff'].append(dict(ms=ms,fit=int(active.sum()),n=int(held.sum()),
          exact=int(np.sum(train&(meta[:,2]==ms))),after=int(np.sum(train&(meta[:,2]<ms))),
          original=a[:,[i,i+4]].mean(0).tolist(),masked=b[:,[i,i+4]].mean(0).tolist()))
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':run()
