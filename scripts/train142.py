"""Train the single 1024 policy from scratch with only the V141 action objective."""
import sys,time,copy,hashlib,os
from pathlib import Path
from train140 import NativePolicy,torch,np,action_losses,read,write,digest,export
from train123 import NativeExperiment
from train115 import load
from train114 import encode

SEED=1181215
EPOCHS=12
BS=32
RATES=[2e-4,2e-4,6e-4,6e-4,5e-4,5e-4,1e-4,6e-4,5e-4]

def fingerprint(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def guard(dest):
    allowed={(dest/name).resolve() for name in ('catch.tmp.pt','catch.pt')}
    def check(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0]))
        if path.suffix.lower() in ('.pt','.pth','.ckpt','.safetensors') or path.name.lower()=='features.npz':
            if path.resolve() not in allowed:raise RuntimeError('External model and features disabled')
    return check

def fresh():
    torch.manual_seed(SEED)
    return NativePolicy()

def split_plan(root,pilot):
    src=root/'forecast115'
    plan=read(src/'plan.json')
    assert not plan['pilot'] and len(plan['validation'])==500
    if pilot:
        demo=read(src/'smoke-plan.json')
        ids={109000000+k+i for k,_,_ in demo['batches'] for i in range(25)}
        demo['validation']=sorted(set(demo['validation'])|(ids&set(plan['validation'])))
        return demo
    return plan

@torch.no_grad()
def normalize(net,rgb,x,ix,tick,tr):
    rows=ix[tr].unique()
    net.obs_mean.copy_(x[rows].mean(0))
    net.obs_scale.copy_(x[rows].std(0).clamp_min(.02))
    reader=net.vision
    marks=x.new_zeros((len(x),8))
    for k in rows.split(128):marks[k]=reader.marks(rgb[k].float()/255.)
    def features(fn):
        return torch.cat([fn(marks[ix[k]],x[ix[k]],tick[k]) for k in tr.split(1024)])
    v=features(reader.vector)
    reader.center.copy_(v.mean(0))
    reader.spread.copy_(v.std(0).clamp_min(.05))
    z=features(lambda *a:encode(reader,*a))
    net.mean.copy_(z.mean(0))
    net.std.copy_(z.std(0).clamp_min(.05))

def train(root,pilot=False):
    started=time.monotonic()
    dest=root/'scratch142'
    if pilot:dest=dest/'pilot'
    dest.mkdir(exist_ok=True,parents=True)
    if any((dest/k).exists() for k in ('catch.pt','catch.tmp.pt','fit.json')):raise FileExistsError(dest)
    sys.addaudithook(guard(dest))
    torch.set_num_threads(2)
    net=fresh()
    initial=fingerprint(net)
    print('random initial state',initial,'no checkpoint, no pretraining',flush=True)
    net.cuda().eval()
    rng=np.random.default_rng(SEED)
    src=root/'forecast115'
    plan=split_plan(root,pilot)
    # Standard data reader also checks legacy arrays. Only observations and controls are used.
    ns,fit,val,(raw,x,u,ix,tick,phase,unused,targets)=load(src,plan)
    del unused,targets
    recipe=NativeExperiment(root)
    recipe.prepare(src,plan,ns,raw)
    rgb=torch.empty_like(raw,dtype=torch.uint8)
    for a,b in zip(raw.split(1024),rgb.split(1024),strict=True):
        b.copy_(a.div(16,rounding_mode='floor'))
        assert torch.equal(b.short()*16,a)
    del a,b,raw
    torch.cuda.empty_cache()
    bounds=np.cumsum([0,*(ns+10)])
    def batch(order):
        return torch.as_tensor(np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in order]),device='cuda')
    tr,valid=batch(fit),batch(val)
    assert len(tr)+len(valid)==len(ix)
    assert torch.all(u[:,6].abs()==1)
    normalize(net,rgb,x,ix,tick,tr)
    edge=(phase<0)&(tick>0)&(u[:,6]!=x[ix[:,-1],33])
    w=torch.where(phase<0,.65/(tick-phase).float(),.35/10)
    def forward(b,black=False):
        rows,inv=torch.unique(ix[b],return_inverse=True)
        lo=rgb[rows].float()/255.
        hi=recipe.fetch(rows)
        if black:lo.zero_();hi.zero_()
        marks,crop=net.frames(lo,hi)
        return net.decide(marks[inv],crop[inv],x[ix[b]],tick[b])[:2]
    def costs(b,p,jaw):
        return action_losses(p,jaw,u[b],w[b],edge[b])
    @torch.no_grad()
    def metric(epoch,black=False):
        pred,jaw=[torch.cat(v) for v in zip(*(forward(b,black) for b in valid.split(128)))]
        m,t=costs(valid,pred,jaw)
        hit=(jaw>=0)==(u[valid,6]>0)
        result=dict(epoch=epoch,motion=float(m),timing=float(t),action=float(m+t),
                    chase_jaw=float(hit[phase[valid]<0].float().mean()))
        assert np.isfinite(list(result.values())).all()
        print('validation',result,'black',black,'elapsed',round(time.monotonic()-started,1),flush=True)
        return result
    groups=[net.vision.detector,net.vision.motion,net.head,net.turn,net.detail,net.robot,net.fuse,net.adjust,net.native]
    assert {id(p) for m in groups for p in m.parameters()}=={id(p) for p in net.parameters()}
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=r) for m,r in zip(groups,RATES,strict=True)],weight_decay=.01)
    epochs=1 if pilot else EPOCHS
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(fit)+BS-1)//BS))
    history=[metric(0)]
    grad={};best=None
    for epoch in range(1,epochs+1):
        order=rng.permutation(fit)
        for j in range(0,len(order),BS):
            b=batch(order[j:j+BS])
            motion,timing=costs(b,*forward(b))
            opt.zero_grad(set_to_none=True)
            (motion+timing).backward()
            if not grad and j==BS:
                for k,m in zip(('vision','motion','head','turn','detail','robot','fusion','adjust','native'),groups,strict=True):
                    grad[k]=float(sum(p.grad.square().sum() for p in m.parameters()).sqrt())
                print('gradients',grad,flush=True)
                assert min(grad.values())>0 and np.isfinite(list(grad.values())).all()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step();sched.step()
        history.append(metric(epoch))
        if best is None or history[epoch]['action']<history[best]['action']:
            best=epoch
            weights=copy.deepcopy(net.state_dict())
    net.load_state_dict(weights,strict=True)
    black=metric(best,True)
    with np.load(recipe.example) as e:sample=tuple(torch.from_numpy(e[k]) for k in ('rgb','state','step'))
    export(net,sample,dest/'catch.pt')
    info=recipe.metadata.copy()
    info.update(run='scratch142',initialization='random',initial_digest=initial,source=None,pretraining=None,
            loss_terms=['motion','timing'],rates=RATES,batch_size=BS,seed=SEED,pilot=pilot,
            plan=digest(src/('smoke-plan.json' if pilot else 'plan.json')),epochs=epochs,history=history,
            best=best,black=black,grad=grad,train=len(fit),validation=len(val),train_windows=len(tr),
            validation_windows=len(valid),parameters=sum(p.numel() for p in net.parameters()),
            weights=digest(dest/'catch.pt'),gpu_MB=torch.cuda.max_memory_allocated()//2**20,
            seconds=time.monotonic()-started)
    write(dest/'fit.json',info)
    print('done',best,info['weights'],flush=True)

if __name__=='__main__':train(Path(sys.argv[1]),'--pilot' in sys.argv)
