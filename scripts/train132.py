"""Fine-tune V128 with a disposable 27-output head and horizon-specific contact cutoffs."""
import os,sys,hashlib,io,zipfile,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'fine120/probe'),str(here.parent/'forecast115')]
from train123 import NativeExperiment,np,torch,train,F,digest
from train118 import read,H

SOURCE='2df0ba28b394650dbac80edf58a2cef3cd14273b35831e735adccaf79d600814'
CACHE='9f047ff0bf5f688a468a886952de43c964eabd60b3b24d3d3cba317415404759'
ARCHIVES=['790d62ef84f2ef8251101a6f38cd3212891033702516cc159d836d19c3bcc832',
          'da49de40a3f519f49b4d8c54f8aa1e673a86caa8303d4e02f58cb634c54f96d2']
FEATURES='d5ef061750f8ade67674c571bcaff7814334e36ed89c103042cfe4e590b79111'
RATES=[1.e-6,4.e-6,6.e-6,1.e-5,6.e-5,5.e-5,4.e-5,6.e-5,8.e-4,6.e-5]

def masks(ms):
    return ms[:,None]>ms.new_tensor([0,20,40,60])

def errors(pred,target):
    # Order: current xyz, current axis, current velocity, future xyz and future axes.
    pos=torch.cat([pred[:,:3],pred[:,9:18]],1).reshape(-1,4,3)
    actual=torch.cat([target[:,:3],target[:,9:18]],1).reshape(-1,4,3)
    axes=torch.cat([pred[:,3:6],pred[:,18:]],1).reshape(-1,4,3)
    true=torch.cat([target[:,3:6],target[:,18:]],1).reshape(-1,4,3)
    # Compare both equivalent cylinder directions, retaining a norm penalty.
    signed=torch.where((axes*true).sum(-1,keepdim=True)<0,-true,true)
    return pos-actual,axes-signed,pred[:,6:9]-target[:,6:9]

def loss_parts(pred,target,valid):
    dp,da,dv=errors(pred,target)
    def cost(x):
        return F.smooth_l1_loss(x,torch.zeros_like(x),beta=.5,reduction='none').mean(-1)
    def mean(v,m):return (v*m).sum()/m.sum().clamp_min(1)
    p=cost(dp);a=cost(da/.35);v=cost(dv)
    now=valid[:,0];future=valid[:,1:]
    return (mean(p[:,0],now),mean(a[:,0],now),mean(v,now),
            mean(p[:,1:],future),mean(a[:,1:],future))

class Targets:
    outputs=27
    def __init__(self,truth,valid,z,fit):
        self.truth=truth;self.valid=valid;self.z=z;self.fit=fit

    def initialize_probe(self,probe):
        # Fixed training-only ridge warm start on the very same V128 fusion vectors.
        x=self.z.astype(float)
        y=self.truth.detach().cpu().numpy()[self.valid[:,0].cpu().numpy()].astype(float)
        flags=self.valid[self.valid[:,0]].cpu().numpy()
        for i in range(4):
            keep=self.fit & flags[:,i]
            cols=list(range(9)) if i==0 else [*range(6+3*i,9+3*i),*range(15+3*i,18+3*i)]
            a=x[keep];b=y[keep][:,cols]
            center=a.mean(0);scale=a.std(0).clip(1.e-4);v=(a-center)/scale
            w=np.linalg.solve(v.T@v+.01*len(v)*np.eye(128),v.T@(b-b.mean(0)))/scale[:,None]
            with torch.no_grad():
                probe.weight[cols]=probe.weight.new_tensor(w.T)
                probe.bias[cols]=probe.bias.new_tensor(b.mean(0)-center@w)

    def radial(self,b,p):
        a=F.normalize(p[:,3:6],dim=-1)
        return p[:,:3]-a*(a*p[:,:3]).sum(1,keepdim=True)

    def __call__(self,b,pred,aux,align):
        p,a,v,f,g=loss_parts(aux,self.truth[b],self.valid[b])
        return p+a+.5*(v+f+g)

    def measure(self,b,pred,aux):
        y=self.truth[b];m=self.valid[b]
        dp,_,dv=errors(aux,y)
        def axes(x):return torch.cat([x[:,3:6],x[:,18:]],1).reshape(-1,4,3)
        deg=torch.rad2deg(torch.acos(F.cosine_similarity(axes(aux),axes(y),dim=-1).abs().clamp_max(1)))
        out=dict(speed_mps=float(dv[m[:,0]].norm(dim=-1).mean()*.5))
        for i,ms in enumerate([0,20,40,60]):
            out[f'xyz{ms}_mm']=float(dp[m[:,i],i].norm(dim=1).mean()*(50 if i else 20))
            out[f'axis{ms}_deg']=float(deg[m[:,i],i].mean())
        return out

class Recipe(NativeExperiment):
    keep_normalization=True
    def __init__(self,root):
        super().__init__(root);self.root=root
        self.metadata.update(run='multi132',rates=RATES,aux_outputs=27,weights_loss=[1,1,1,1,.5,.5,.5],
            archives=ARCHIVES,features=FEATURES)
        self.pilot_plan=root/'mt132/pilot-plan.json'
    def initialize(self,net,initial):return initial
    def make_objective(self,plan,ns,fit,val,obs,rot,raw,u,tick,phase):
        root=self.root;src=root/'audit131'
        paths=[root/'mt132/local.zip',src/'prepared.zip']
        assert list(map(digest,paths))==ARCHIVES
        if not plan['pilot']:assert self.metadata['cache_digest']==CACHE
        ids=np.array([109000000+k+j for k,_,_ in plan['batches'] for j in range(25)])
        assert not set(ids[fit]).intersection(read(root/'forecast115/plan.json')['validation'])
        chase=phase<0
        if getattr(self,'from_scratch',False):
            z=None
            meta=self.label_metadata(plan,u[chase],ns)
        else:
            assert digest(src/'features.npz')==FEATURES
            with np.load(src/'features.npz') as f:
                assert str(f['model'])==SOURCE and str(f['cache'])==CACHE
                z=f['z'];metadata=f['meta'];cached=f['y']
            keep=np.isin(metadata[:,0],ids)
            meta=metadata[keep];z=z[keep]
            np.testing.assert_array_equal(cached[keep],raw[chase].cpu().numpy())
        np.testing.assert_array_equal(meta[:,0],np.repeat(ids,ns))
        np.testing.assert_array_equal(meta[:,1],tick[chase].cpu().numpy())
        assert (meta[:,2]>0).all()
        xyz=[]
        with zipfile.ZipFile(paths[0]) as local,zipfile.ZipFile(paths[1]) as remote:
            for key,side,h in plan['batches']:
                source=local if side=='local' else remote
                with np.load(io.BytesIO(source.read(f'{key}.npz'))) as ar:
                    assert str(ar['source'])==h
                    xyz.append(ar['current'])
        current=torch.zeros_like(raw[:,:3])
        current[chase]=current.new_tensor(np.vstack(xyz))
        target=torch.cat([current/.02,raw[:,21:24],raw[:,18:21]/.5,raw[:,:9]/.05,raw[:,9:18]],1)
        ms=torch.zeros_like(tick)
        ms[chase]=ms.new_tensor(meta[:,2])
        valid=masks(ms)
        assert torch.equal(valid[:,0],chase) and torch.isfinite(target).all()
        tr=np.isin(meta[:,0],ids[fit])
        eligible=valid[chase].cpu().numpy()
        counts=[eligible[q].sum(0).tolist() for q in (tr,~tr)]
        if not plan['pilot']:assert counts==[[56916,46916,36916,27031],[2774,2274,1774,1281]]
        self.metadata.update(counts=counts,target_digest=hashlib.sha256(target.cpu().numpy().tobytes()).hexdigest())
        print('verified labels',counts,flush=True)
        result=Targets(target,valid,z,tr)
        result.meta=meta
        return result

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    recipe=Recipe(root);base=root/'branch128'
    assert digest(base/'catch.pt')==SOURCE
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(root/'multi132',1 if pilot else 4,pilot,model_factory=recipe.model,initial_dir=base,experiment=recipe)
    assert digest(base/'catch.pt')==SOURCE
