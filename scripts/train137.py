"""Fresh initialization, training-only landmark/motion pretraining, joint action training."""
import sys,hashlib,json
from pathlib import Path
from train136 import Balanced,BalancedTargets,torch,np,F,read,train
from train114 import encode
from native123 import project

RATES=[1.e-5,2.e-4,6.e-4,6.e-4,5.e-4,5.e-4,1.e-4,6.e-4,8.e-4,5.e-4]
EPOCHS=12

def fingerprint(net):
    h=hashlib.sha256()
    for key,value in net.state_dict().items():
        h.update(key.encode())
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def targets_world(hand,rotation,local):
    tcp=hand+.103*rotation[:,:,2]
    obj=tcp+torch.bmm(rotation,local[:,:,None]).squeeze(-1)
    return torch.stack((obj,tcp),1)

def project_grid(points):
    center,rot,f=project()
    uvz=(points-points.new_tensor(center))@points.new_tensor(rot).T
    assert (uvz[:,:,2]>0).all()
    return (512+f*uvz[:,:,:2]/uvz[:,:,2:])/4-.125*3

class FreshTargets(BalancedTargets):
    def initialize_probe(self,probe):
        # No previous embedding, ridge fit or checkpoint. Keep random torch initialization.
        assert self.z is None and probe.out_features==33

class Fresh(Balanced):
    from_scratch=True
    keep_normalization=False
    batch_size=32
    def __init__(self,root):
        super().__init__(root)
        self.metadata.pop('features')
        self.metadata.update(run='scratch137',initialization='random',rates=RATES,batch_size=self.batch_size)
        self.pilot_plan=root/'mt137/pilot-plan.json'

    def start_new(self,net):
        self.metadata['initial_digest']=fingerprint(net)
        print('random initial state',self.metadata['initial_digest'],flush=True)

    def compact(self,rgb):
        # NativeExperiment.prepare writes the exact byte mean multiplied by 16.
        buf=torch.empty_like(rgb,dtype=torch.uint8)
        for block,dest in zip(rgb.split(1024),buf.split(1024),strict=True):
            dest.copy_(block.div(16,rounding_mode='floor'))
            if not torch.equal(dest.short()*16,block):
                raise ValueError('Lossy frame conversion')
        self.metadata['rgb8_bytes']=buf.numel()
        return buf

    def label_metadata(self,plan,u,ns):
        rows=[]
        for k,side,_ in plan['batches']:
            with np.load(self.root/'forecast115'/side/f'{k}.npz') as f:
                for item in f['audit']:
                    ident,n,ms=map(int,item[[0,1,6]])
                    assert 0<=n*20-ms<20
                    rows.extend([ident,t,ms-20*t] for t in range(n))
        meta=np.array(rows)
        jaw=u[:,6].cpu().numpy()
        edge=(meta[:,1]>0)&(jaw>0)&(np.roll(jaw,1)<0)
        return np.column_stack([meta,edge.astype(int)])

    def make_objective(self,*args):
        obj=super().make_objective(*args)
        return FreshTargets(obj,obj.window,obj.open_weight)

    def bootstrap(self,net,obj,rgb,x,ix,tick,tr,valid,rot,pilot):
        fit=tr[obj.valid[tr,0]];test=valid[obj.valid[valid,0]]
        reader=net.vision
        hand=x[ix[:,-1],48:51]
        R=hand.new_tensor(rot)
        points=targets_world(hand,R,obj.truth[:,:3]*.02)
        uv=project_grid(points)
        # Current camera view and current wrist-frame motion only. Validation is read-only.
        n,m=(120,90) if pilot else (1800,2500)
        def frames(b):return rgb[ix[b,-1]].float()/255.
        def sample(size):return fit[torch.randint(len(fit),(size,),device='cuda')]
        @torch.no_grad()
        def error():
            b=test[:2048]
            marks=torch.cat([reader.marks(frames(k)) for k in b.split(128)])
            return (marks[:,:2]*64+127.5-uv[b,0]).norm(dim=-1).median().item()*4
        initial=error()
        opt=torch.optim.AdamW(reader.detector.parameters(),lr=.003)
        for j in range(n):
            b=sample(64)
            d=(reader.grid[None,None]-uv[b,:,None]).square().sum(-1)
            target=torch.exp(-d/32)
            cost=F.binary_cross_entropy_with_logits(reader.heat(frames(b)),target,reduction='none')
            loss=(cost*(1+90*target)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        after=error()
        print('pretrain cylinder pixel median',initial,after,flush=True)
        with torch.no_grad():
            marks=torch.cat([reader.marks(block.float()/255.) for block in rgb.split(128)])
            def vectors(b):return reader.vector(marks[ix[b]],x[ix[b]],tick[b])
            vectors_all=torch.cat([vectors(b) for b in torch.arange(len(ix),device='cuda').split(1024)])
            reader.center.copy_(vectors_all[fit].mean(0))
            reader.spread.copy_(vectors_all[fit].std(0).clamp_min(.05))
            target=torch.cat([obj.truth[:,:3]*.02,obj.truth[:,6:9]*.5],1)
        @torch.no_grad()
        def motion_error():
            d=reader.predict(vectors_all[test])-target[test]
            return [float(d[:,:3].norm(dim=1).mean()*1000),float(d[:,3:].norm(dim=1).mean())]
        before=motion_error()
        opt=torch.optim.AdamW(reader.motion.parameters(),lr=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,m)
        scale=target.new_tensor([.02]*3+[.5]*3)
        for j in range(m):
            b=sample(192)
            err=(reader.predict(vectors_all[b])-target[b])/scale
            loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.5,reduction='none')
            loss=loss[:,:3].mean()+((1+.7*obj.window[b])*loss[:,3:].mean(1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        final=motion_error()
        print('pretrain position mm and speed m/s',before,final,flush=True)
        with torch.no_grad():
            data=torch.cat([encode(reader,marks[ix[k]],x[ix[k]],tick[k]) for k in tr.split(1024)])
            net.mean.copy_(data.mean(0));net.std.copy_(data.std(0).clamp_min(.05))
        self.metadata['pretraining']=dict(steps=[n,m],count=len(fit),validation=len(test),
            pixel_median=[initial,after],motion=[before,final],normalization_windows=len(tr))

def restrict_inputs(dest):
    # Fail closed on any historical checkpoint or cached policy embedding.
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        name=str(args[0]).lower().replace(chr(92),'/')
        if name.endswith('/audit131/features.npz'):raise RuntimeError('No previous embedding')
        if name.endswith(('.pt','.pth','.ckpt')) and Path(args[0]).resolve().parent!=dest.resolve():
            raise RuntimeError('No previous weights')
    sys.addaudithook(guard)

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    out=root/'scratch137'
    restrict_inputs(out/'pilot' if pilot else out)
    recipe=Fresh(root)
    if pilot:
        plan=read(root/'forecast115/smoke-plan.json')
        held=read(root/'forecast115/plan.json')['validation']
        ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
        plan['validation']=sorted(set(plan['validation'])|(ids&set(held)))
        recipe.pilot_plan.write_text(json.dumps(plan))
    train(out,1 if pilot else EPOCHS,pilot,model_factory=recipe.model,experiment=recipe)
