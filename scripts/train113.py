"""Auxiliary supervision of the shared policy. Only the ordinary four-output Joint is exported."""
import sys,time,csv
from pathlib import Path
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(root/'round111'),str(root/'round110'),str(root/'joint105'),str(root/'check104'),str(root/'stable103')]
from train111 import torch,np,F,loadset,Joint,read,write,digest,export,objective,H
from train_active_catch import encode
from torch import nn

def align(out,ns,u,phase):
    parts={}
    for side in ['local','remote']:
        with np.load(out/(side+'.npz')) as d:
            k=0
            for key,sha,n,c in zip(d['ids'],d['sha'],d['n'],d['close'],strict=True):
                assert int(key) not in parts
                parts[int(key)]=(str(sha),int(c),k,int(n))
                k+=n
            assert k==len(d['y'])==len(d['u'])
    assert set(parts)==set(range(10001,20038))
    with (out.parent/'round110/index.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))[1:]
    target=np.zeros((len(u),16),np.float32)
    focus=np.zeros(len(u),bool)
    pos=0;acts=u.cpu().numpy()
    with np.load(out/'remote.npz') as a,np.load(out/'local.npz') as b:
        inputs=[(v['y'],v['u']) for v in [a,b]]
    for j,(n,r) in enumerate(zip(ns,rows,strict=True)):
        i=j+10001
        sha,c,k,m=parts[i]
        assert r[23]==sha and n==m and int(r[0])==109000000+i and 0<c<n
        y,action=inputs[int(10038<=i<14038)]
        assert np.array_equal(acts[pos:pos+n],action[k:k+n])
        assert action[k+c-1,3]<0 and (action[k+c:k+n,3]>0).all()
        segment=y[k:k+n]
        assert np.array_equal(np.rint(segment[:,15]*1000),int(r[7])-np.arange(n)*20)
        target[pos:pos+n]=segment
        focus[pos+max(0,c-3):pos+c+1]=True
        pos+=n+H
    assert pos==len(u) and np.isfinite(target).all()
    assert np.array_equal(target[:,15]>0,phase.cpu().numpy()<0)
    return torch.from_numpy(target).to(u.device),torch.from_numpy(focus).to(u.device)

def features(net,rgb,x,ix,tick,b):
    unique,inv=torch.unique(ix[b],return_inverse=True)
    marks=net.vision.marks(rgb[unique].float()/4080.)
    code=encode(net.vision,marks[inv],x[ix[b]],tick[b])
    h=((code-net.mean)/net.std).clamp(-6,6)
    for layer in list(net.head.children())[:-1]:h=layer(h)
    return net.head[-1](h),h

def terms(y,pred,u,phase,w,target,focus):
    # Extra weight from 60 ms before the last active close through that command.
    scale=w*(1.+.55*focus.float())
    act=(objective(y,u,phase)*scale).sum()/scale.sum()
    raw=F.smooth_l1_loss(pred,target,beta=.5,reduction='none')
    err=(raw[:,:3].mean(1)+raw[:,3:6].mean(1)+2*raw[:,6:9].mean(1)+
          1.5*raw[:,9:12].mean(1)+1.5*raw[:,12:15].mean(1)+raw[:,15])/8
    mask=(phase<0).float()*(1+focus.float())
    aux=(err*mask).sum()/mask.sum().clamp_min(1)
    return act,aux

def train(out,epochs):
    torch.set_num_threads(2)
    seed=1131215;torch.manual_seed(seed);start=time.time()
    src=out.parent/'round111';base=src/'catch.pt'
    assert digest(base)==read(src/'fit.json')['weights']
    net=Joint()
    initial=torch.jit.load(str(base),map_location='cpu').state_dict()
    net.load_state_dict(initial);net.eval().cuda()
    rgb,x,u,ix,tick,phase,w,ns=loadset(src)
    raw,focus=align(out,ns,u,phase)
    pursue=phase<0
    center=raw[pursue].mean(0)
    std=raw[pursue].std(0).clamp_min(1.e-5)
    target=(raw-center)/std
    # Training probe sees only shared action features. Never part of the exported graph.
    probe=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,16)).cuda()
    groups=[net.vision.detector,net.vision.motion,net.head,probe]
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=lr) for m,lr in zip(groups,[1.0e-5,4.e-5,7.e-5,1.e-3])],weight_decay=.01)
    bounds=np.cumsum([0,*(np.array(ns)+H)])
    batches=(len(ns)+11)//12
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*batches)
    rng=np.random.default_rng(seed);history=[];grad={}
    print('data',torch.cuda.get_device_name(0),len(ns),len(u),int(focus.sum()),flush=True)
    @torch.no_grad()
    def evaluate(epoch):
        acts=[];preds=[]
        for b in torch.arange(len(u),device='cuda').split(128):
            y,h=features(net,rgb,x,ix,tick,b)
            acts.append(y);preds.append(probe(h))
        y=torch.cat(acts);pred=torch.cat(preds)
        assert torch.isfinite(y).all() and torch.isfinite(pred).all()
        act,aux=terms(y,pred,u,phase,w,target,focus)
        err=objective(y,u,phase)
        rec=dict(epoch=epoch,action=float(act),chase=float(err[pursue].mean()),near_close=float(err[focus].mean()),
          hold=float(err[~pursue].mean()),jaw=float(((y[focus,3]>=0)==(u[focus,3]>0)).float().mean()))
        if epoch:
            d=pred[focus]*std+center-raw[focus]
            rec.update(aux=float(aux),now_mm=float(1000*d[:,:3].norm(dim=1).mean()),
                       dv_mps=float(d[:,3:6].norm(dim=1).mean()),future_mm=float(1000*d[:,6:9].norm(dim=1).mean()),
                       offset_mm=float(1000*d[:,9:12].norm(dim=1).mean()),radial_mm=float(1000*d[:,12:15].norm(dim=1).mean()),
                       time_ms=float(1000*d[:,15].abs().mean()))
        history.append(rec);print('metrics',rec,round(time.time()-start,1),flush=True)
    evaluate(0)
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(ns));cnt=0
        for j in range(0,len(order),12):
            b=torch.as_tensor(np.concatenate([np.arange(bounds[k],bounds[k+1]) for k in order[j:j+12]]),device='cuda')
            y,h=features(net,rgb,x,ix,tick,b)
            act,aux=terms(y,probe(h),u[b],phase[b],w[b],target[b],focus[b])
            opt.zero_grad(set_to_none=True)
            if not grad:
                for name,loss in [('action',act),('geometry',aux)]:
                    norm=[]
                    for group in groups[:3]:
                        ds=torch.autograd.grad(loss,list(group.parameters()),retain_graph=True,allow_unused=True)
                        norm.append(float(sum(v.square().sum() for v in ds if v is not None).sqrt()))
                    assert np.isfinite(norm).all() and min(norm)>0
                    grad[name]=norm
                print('gradients',grad,flush=True)
            (act+.45*aux).backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(probe.parameters()),2.,error_if_nonfinite=True)
            opt.step();schedule.step();cnt+=len(b)
        assert cnt==len(u)
        evaluate(epoch)
    assert all(not torch.equal(p.detach().cpu(),initial[k]) for k,p in net.named_parameters())
    with np.load(out.parent/'round110/example.npz') as e:
        sample=tuple(torch.from_numpy(e[k]) for k in ('rgb','state','step'))
    export(net,sample,out/'catch.pt')
    check=torch.jit.load(str(out/'catch.pt'),map_location='cpu')
    assert set(check.state_dict())==set(initial)
    report=dict(epochs=epochs,seed=seed,history=history,grad=grad,weights=digest(out/'catch.pt'),source=digest(base),
                trajectories=len(ns),windows=len(u),focus=int(focus.sum()),chase=int(pursue.sum()),
                seconds=round(time.time()-start,1),targets=[digest(out/(side+'.npz')) for side in ['local','remote']])
    write(out/'fit.json',report)
    print('done',report['weights'],report['seconds'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]),int(sys.argv[2]))
