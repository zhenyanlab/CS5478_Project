"""Joint RGB / robot policy with bounded 3D wrist control. The geometry probe is discarded."""
from pathlib import Path
import io,sys,zipfile,time,copy
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(root/'lead113'),str(root/'round111')]
from train113 import Joint,torch,np,nn,F,encode,export,read,write,digest,objective
from train111 import layout,H

class Seven(Joint):
    def __init__(self):
        super().__init__()
        self.turn=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,3))
        nn.init.zeros_(self.turn[-1].weight)
        nn.init.zeros_(self.turn[-1].bias)

    def outputs(self,marks,state,step):
        h=((encode(self.vision,marks,state,step)-self.mean)/self.std).clamp(-6,6)
        for layer in list(self.head.children())[:-1]:h=layer(h)
        a=self.head[-1](h)
        w=self.turn(h).tanh()
        w=.55*w/w.norm(dim=1,keepdim=True).clamp_min(1.)
        return a,w,h

    def forward(self,rgb,state,step):
        raw=rgb.reshape(-1,256,256,3).permute(0,3,1,2).float()
        marks=self.vision.marks(F.avg_pool2d(raw,4)/255.).reshape(-1,8,8)
        a,w,_=self.outputs(marks,state,step)
        return torch.cat((a[:,:3].tanh(),w,torch.where(a[:,3:]>=0,1.,-1.)),1)

def load(out):
    parts=[];ns=[];ids=[];sha=[]
    with zipfile.ZipFile(out/'features.zip') as z:
        assert z.namelist()==[f'{k}.npz' for k in range(114001,114501,25)]
        for name in z.namelist():
            with np.load(io.BytesIO(z.read(name))) as p:
                ns.extend(p['audit'][:,1].astype(int));ids.extend(p['audit'][:,0].astype(int))
                sha.extend(p['sha']);parts.append(tuple(p[k] for k in ['rgb','obs','u','y']))
    rgb,x,u,raw=[np.concatenate(v) for v in zip(*parts)]
    assert ids==list(range(109114001,109114501)) and len(set(sha))==500
    ix,tick,phase,w=layout(ns)
    assert len(x)==len(rgb)==len(u)+7*500 and x.shape[1]==54 and u.shape==(len(ix),7)
    assert rgb.dtype==np.int16 and 0<=rgb.min()<=rgb.max()<=4080
    assert np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(raw).all()
    np.testing.assert_allclose(x[ix[tick>0,-1],27:34],u[np.flatnonzero(tick>0)-1],atol=1e-6)
    y=np.zeros((len(u),22),np.float32);y[phase<0]=raw
    assert np.all(y[phase<0,15]>0) and np.all(u[phase>=0,6]>0)
    return np.asarray(ns),[torch.from_numpy(d).cuda() for d in (rgb,x,u,ix,tick,phase,w.astype(np.float32),y)]

def train(out,epochs):
    seed=1141215;torch.manual_seed(seed);torch.set_num_threads(2)
    rng=np.random.default_rng(seed);start=time.time()
    base=out.parent/'lead113'/'catch.pt'
    assert digest(base)==read(base.parent/'fit.json')['weights']
    net=Seven()
    initial=torch.jit.load(str(base),map_location='cpu').state_dict()
    missing,extra=net.load_state_dict(initial,strict=False)
    assert not extra and missing and all(k.startswith('turn.') for k in missing)
    net.eval().cuda()
    ns,(rgb,x,u,ix,tick,phase,w,raw)=load(out)
    bounds=np.cumsum([0,*(ns+H)])
    def indices(order):
        return torch.as_tensor(np.concatenate([np.arange(bounds[k],bounds[k+1]) for k in order]),device='cuda')
    subset=rng.permutation(len(ns));fit=subset[:450];val=subset[450:]
    train_ix=indices(fit);valid=indices(val)
    pursue=train_ix[phase[train_ix]<0]
    center=raw[pursue].mean(0);std=raw[pursue].std(0).clamp_min(1.e-5)
    target=(raw-center)/std
    probe=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,22)).cuda()
    modules=[net.vision.detector,net.vision.motion,net.head,net.turn,probe]
    rates=[5.e-6,1.e-5,1.e-5,.0015,.0015]
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=r) for m,r in zip(modules,rates)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(fit)+11)//12))
    def forward(b):
        unique,inv=torch.unique(ix[b],return_inverse=True)
        marks=net.vision.marks(rgb[unique].float()/4080.)
        a,r,h=net.outputs(marks[inv],x[ix[b]],tick[b])
        return a,r,probe(h)
    def losses(b,a,r,p):
        base_loss=objective(a,u[b][:,[0,1,2,6]],phase[b])
        rot=F.smooth_l1_loss(r,u[b,3:6],beta=.12,reduction='none').mean(1)
        def mean(d):return (d*w[b]).sum()/w[b].sum()
        aux=F.smooth_l1_loss(p,target[b],beta=.5,reduction='none')
        aux=.5*(aux[:,:16].mean(1)+aux[:,16:].mean(1))
        return mean(base_loss),mean(rot),aux[phase[b]<0].mean()
    @torch.no_grad()
    def evaluate(epoch):
        b=valid
        a,r,p=[torch.cat(v) for v in zip(*(forward(q) for q in b.split(128)))]
        act,rot,aux=losses(b,a,r,p)
        mask=phase[b]<0
        err=((p*std+center)-raw[b])[mask]
        rec=dict(epoch=epoch,loss=float(act+2*rot),base=float(act),rotation=float(rot),aux=float(aux),
                 turn_mae=float((r-u[b,3:6])[mask].abs().mean()),xyz_mae=float((a[:,:3].tanh()-u[b,:3])[mask].abs().mean()),
                 jaw=float(((a[:,3]>=0)==(u[b,6]>0))[mask].float().mean()),spin_error=float(err[:,19:].norm(dim=1).mean()))
        assert np.isfinite(list(rec.values())).all()
        print('epoch',epoch,'loss',round(rec['loss'],5),'turn',round(rec['turn_mae'],5),'xyz',round(rec['xyz_mae'],5),flush=True)
        return rec
    print('train',len(train_ix),'val',len(valid),'GPU',torch.cuda.get_device_name(0),flush=True)
    history=[evaluate(0)];best=None;grad={}
    for epoch in range(1,epochs+1):
        order=rng.permutation(fit)
        for j in range(0,len(order),12):
            b=indices(order[j:j+12])
            act,rot,aux=losses(b,*forward(b))
            opt.zero_grad(set_to_none=True)
            (act+2*rot+.4*aux).backward()
            if not grad:
                for name,m in zip(['vision','motion','head','rotation','auxiliary'],modules):
                    grad[name]=float(sum(p.grad.square().sum() for p in m.parameters() if p.grad is not None).sqrt())
                assert min(grad.values())>0 and np.isfinite(list(grad.values())).all()
                print('grad',grad,flush=True)
            torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(probe.parameters()),2.,error_if_nonfinite=True)
            opt.step();sched.step()
        history.append(evaluate(epoch))
        if best is None or history[-1]['loss']<history[best]['loss']:
            weights=copy.deepcopy(net.state_dict());best=epoch
    net.load_state_dict(weights)
    with np.load(out/'example.npz') as e:sample=tuple(torch.from_numpy(e[k]) for k in ('rgb','state','step'))
    export(net,sample,out/'catch.pt')
    check=torch.jit.load(str(out/'catch.pt'),map_location='cpu')
    assert set(check.state_dict())==set(net.state_dict()) and check(*sample).shape==(1,7)
    report=dict(history=history,best=best,epochs=epochs,seed=seed,grad=grad,weights=digest(out/'catch.pt'),
                source=digest(base),features=digest(out/'features.zip'),validation_ids=(val+109114001).tolist(),
                train=len(fit),validation=len(val),train_windows=len(train_ix),valid_windows=len(valid),
                train_chase=len(pursue),seconds=round(time.time()-start,1))
    write(out/'fit.json',report);print('done',best,report['weights'],report['seconds'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]),int(sys.argv[2]))
