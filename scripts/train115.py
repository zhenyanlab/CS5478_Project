"""One deployed policy. Only training sees the 20/40/60 ms forecast targets."""
import sys,time,copy,csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root/'wrist114'),str(Path.cwd()/'scripts')]
from train114 import Seven,torch,np,nn,F,layout,H,read,write,export,digest

def weighting(ns,u):
    # Include the decision initiating the final close and the three preceding decisions.
    nsteps=sum(ns)+len(ns)*H
    boost=np.ones(nsteps,dtype=np.float32);k=0
    for n in ns:
        grip=u[k:k+n,6];closed=np.flatnonzero((grip[:-1]<0)&(grip[1:]>0))+1
        if not len(closed) or grip[-1]<=0:raise ValueError('missing active closure')
        j=k+closed[-1]
        boost[max(k,j-3):j+1]=2.
        boost[k+n:k+n+2]=3.
        k+=n+H
    return boost

def load(out,plan):
    keys=plan['batches'];ids=[];ns=[];hashes=set();files=[]
    for k,folder,sha in keys:
        p=out/folder/f'{k}.npz'
        if digest(p)!=sha:raise ValueError(f'bad features {p}')
        with np.load(p) as data:
            idx=data['audit'][:,0].astype(int)
            assert idx.tolist()==list(range(k+109000000,k+109000025))
            ns.extend(data['audit'][:,1].astype(int));ids.extend(idx)
            hashes.update(data['sha'].tolist())
        files.append(p)
    assert len(ids)==len(hashes)==len(set(ids))
    print('read',len(ids),len(files),flush=True)
    ix,tick,phase,_=layout(ns)
    n=len(ix);N=n+7*len(ids)
    rgb=torch.empty((N,3,64,64),device='cuda',dtype=torch.int16)
    x=np.empty((N,54),np.float32);u=np.empty((n,7),np.float32);y=np.empty((n,28),np.float32)
    k=j=0
    for p in files:
        with np.load(p) as data:
            raw,a=data['rgb'],data['u']
            assert raw.dtype==np.int16 and raw.min()>=0 and raw.max()<=4080 and len(raw)==len(a)+7*25
            rgb[k:k+len(raw)].copy_(torch.from_numpy(raw))
            x[k:k+len(raw)]=data['obs']
            u[j:j+len(a)]=a;y[j:j+len(a)]=data['y']
            k+=len(raw);j+=len(a)
    assert (k,j)==(N,n) and all(np.isfinite(ar).all() for ar in [x,u,y])
    np.testing.assert_allclose(x[ix[tick>0,-1],27:34],u[np.flatnonzero(tick>0)-1],atol=1.e-6)
    assert np.all(u[phase>=0,6]==1) and np.abs(u).max()<=1
    # Same total base weight per trajectory, with 65/35 pursuit vs hold.
    # Replace the previous first-two-step boost instead of stacking it.
    steps=np.repeat(ns,np.array(ns)+H)
    w=(np.where(phase<0,.65/steps,.35/H)*weighting(ns,u)).astype(np.float32)
    split=np.isin(ids,plan['validation'])
    assert split.sum()==len(plan['validation']) and 0<split.sum()<len(ids)
    if not plan['pilot']:
        assert len(ids)==10500 and split.sum()==500 and min(np.array(ids)[split])>=109115001
    return np.array(ns),np.flatnonzero(~split),np.flatnonzero(split),[rgb,*[torch.from_numpy(a).cuda() for a in (x,u,ix,tick,phase,w,y)]]

def losses(a,r,p,cmd,target,w):
    def mean(t):return (t*w).sum()/w.sum()
    def huber(q,b,beta=.5):return F.smooth_l1_loss(q,b,beta=beta,reduction='none').mean(1)
    xyz=mean(huber(a[:,:3].tanh(),cmd[:,:3],.2))
    rotation=mean(huber(r/.55,cmd[:,3:6]/.55,.2))
    grip=mean(F.softplus(-cmd[:,6]*a[:,3]))
    pos=mean(huber(p[:,:9],target[:,:9]))
    # Training-only supplementary current orientation, angular speed and skew.
    orient=.75*mean(huber(p[:,9:18],target[:,9:18]))+.25*mean(huber(p[:,21:],target[:,21:]))
    vel=mean(huber(p[:,18:21],target[:,18:21]))
    return xyz+2*rotation+grip,1.5*pos+2*orient+1.5*vel

def train(out,plan_path,epochs):
    plan=read(plan_path)
    dest=out/'smoke' if plan['pilot'] else out
    dest.mkdir(exist_ok=True)
    tm=time.time();seed=1151215;rng=np.random.default_rng(seed)
    torch.manual_seed(seed);torch.set_num_threads(2)
    base=out.parent/'wrist114/catch.pt'
    assert digest(base)==plan['base']==read(base.parent/'fit.json')['weights']
    net=Seven()
    net.load_state_dict(torch.jit.load(str(base),map_location='cpu').state_dict())
    net.cuda().eval()
    ns,fit,val,(rgb,x,u,ix,tick,phase,w,raw)=load(out,plan)
    bounds=np.cumsum([0,*(ns+H)])
    def indices(order):return torch.as_tensor(np.concatenate([np.arange(bounds[k],bounds[k+1]) for k in order]),device='cuda')
    train_idx=indices(fit);valid=indices(val)
    center=raw[train_idx].mean(0);scale=raw[train_idx].std(0).clamp_min(1.e-5)
    target=(raw-center)/scale
    probe=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,28)).cuda()
    modules=[net.vision.detector,net.vision.motion,net.head,net.turn,probe]
    rates=[4.e-6,1.6e-5,3.e-5,1.3e-4,1.e-3]
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=r) for m,r in zip(modules,rates)],weight_decay=.01)
    bs=16
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(fit)+bs-1)//bs))
    def forward(b):
        unique,inv=torch.unique(ix[b],return_inverse=True)
        marks=net.vision.marks(rgb[unique].float()/4080.)
        a,r,h=net.outputs(marks[inv],x[ix[b]],tick[b])
        return a,r,probe(h)
    @torch.no_grad()
    def evaluate(epoch):
        b=valid;a,r,p=[torch.cat(v) for v in zip(*(forward(q) for q in b.split(128)))]
        act,aux=losses(a,r,p,u[b],target[b],w[b])
        mask=phase[b]<0;delta=(p*scale+center-raw[b])[mask]
        axis=(p*scale+center)[mask,9:18].reshape(-1,3,3)
        actual=raw[b][mask,9:18].reshape(-1,3,3)
        deg=torch.rad2deg(torch.acos(F.cosine_similarity(axis,actual,dim=2).abs().clamp(0,1)))
        rec=dict(epoch=epoch,action=float(act),aux=float(aux),turn=float((r-u[b,3:6])[mask].abs().mean()),
                 xyz=float((a[:,:3].tanh()-u[b,:3])[mask].abs().mean()),
                 jaw=float(((a[:,3]>=0)==(u[b,6]>0))[mask].float().mean()),
                 position_mm=(1000*delta[:,:9].reshape(-1,3,3).norm(dim=2).mean(0)).tolist(),
                 axis_deg=deg.mean(0).tolist(),velocity=float(delta[:,18:21].norm(dim=1).mean()))
        assert all(np.isfinite(v).all() for v in rec.values())
        print('epoch',epoch,'action',round(rec['action'],5),'aux',round(rec['aux'],5),'elapsed',round(time.time()-tm,1),flush=True)
        return rec
    print('train',len(train_idx),'val',len(valid),torch.cuda.get_device_name(0),flush=True)
    history=[evaluate(0)];grad={};best=None
    for epoch in range(1,epochs+1):
        order=rng.permutation(fit)
        for j in range(0,len(order),bs):
            b=indices(order[j:j+bs])
            act,aux=losses(*forward(b),u[b],target[b],w[b])
            opt.zero_grad(set_to_none=True)
            if not grad:
                for name,loss in [('action',act),('forecast',aux)]:
                    v=torch.autograd.grad(loss,list(net.vision.detector.parameters()),retain_graph=True)
                    grad[name+'_to_vision']=float(sum(d.square().sum() for d in v).sqrt())
            (act+aux).backward()
            if 'turn' not in grad:
                for name,m in zip(['vision','motion','head','turn','probe'],modules):
                    grad[name]=float(sum(v.grad.square().sum() for v in m.parameters() if v.grad is not None).sqrt())
                assert min(grad.values())>0 and np.isfinite(list(grad.values())).all()
                print('gradient',grad,flush=True)
            torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(probe.parameters()),2.,error_if_nonfinite=True)
            opt.step();sched.step()
        history.append(evaluate(epoch))
        if best is None or history[-1]['action']<history[best]['action']:
            weights=copy.deepcopy(net.state_dict());best=epoch
    net.load_state_dict(weights)
    with np.load(out/'example.npz') as e:sample=tuple(torch.from_numpy(e[k]) for k in ('rgb','state','step'))
    export(net,sample,dest/'catch.pt')
    check=torch.jit.load(str(dest/'catch.pt'),map_location='cpu')
    assert set(check.state_dict())==set(net.state_dict()) and check(*sample).shape==(1,7)
    info=dict(history=history,best=best,epochs=epochs,seed=seed,grad=grad,weights=digest(dest/'catch.pt'),
              source=digest(base),plan=digest(plan_path),train=len(fit),validation=len(val),pilot=plan['pilot'],
              train_windows=len(train_idx),valid_windows=len(valid),chase=int((phase[train_idx]<0).sum()),
              seconds=round(time.time()-tm,1),gpu_MB=torch.cuda.max_memory_allocated()//2**20)
    write(dest/'fit.json',info);print('done',best,info['weights'],info['seconds'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
