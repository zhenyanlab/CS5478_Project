"""Single causal policy. The cylinder offset regressor exists only during training."""
from pathlib import Path
import sys,copy,time
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'forecast115'))
from train115 import Seven,torch,nn,F,np,load,read,write,digest,export,H

class Aligned(Seven):
    def __init__(self):
        super().__init__()
        self.register_buffer('obs_mean',torch.zeros(54))
        self.register_buffer('obs_scale',torch.ones(54))
        y,x=torch.meshgrid(torch.arange(12)-5.5,torch.arange(12)-5.5,indexing='ij')
        self.register_buffer('mesh',torch.stack([x,y],dim=-1)[None]/32.)
        self.detail=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.SiLU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU(),
            nn.Conv2d(24,24,3,stride=2,padding=1),nn.SiLU(),nn.Flatten(),
            nn.Linear(24*3*3,40),nn.LayerNorm(40),nn.SiLU())
        self.robot=nn.Sequential(nn.Linear(54,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(8*80+128,256),nn.LayerNorm(256),nn.SiLU(),
                                nn.Linear(256,128),nn.LayerNorm(128),nn.SiLU())
        self.adjust=nn.Linear(128,7)
        nn.init.zeros_(self.adjust.weight);nn.init.zeros_(self.adjust.bias)

    def frames(self,pooled):
        marks=self.vision.marks(pooled)
        # The first learned landmark locates the object. No ground-truth ROI or colour filter.
        grid=marks[:,None,None,:2]*.5+self.mesh
        local=F.grid_sample(pooled,grid,mode='bilinear',padding_mode='border',align_corners=False)
        return marks,self.detail((local-.5)*2.)

    def combine(self,h,s,crop):
        return self.fuse(torch.cat([h,s.flatten(1),crop.flatten(1)],1))

    def decide(self,marks,crop,state,step):
        a,r,h=super().outputs(marks,state,step)
        s=self.robot(((state-self.obs_mean)/self.obs_scale).clamp(-6,6))
        z=self.combine(h,s,crop)
        delta=self.adjust(z)
        move=(a[:,:3]+delta[:,:3]).tanh()
        turn=r+.35*delta[:,3:6].tanh()
        turn=turn/(turn.norm(dim=1,keepdim=True)/.55).clamp_min(1.)
        return torch.cat([move,turn],1),a[:,3]+delta[:,6],z

    def forward(self,rgb,state,step):
        raw=rgb.reshape(-1,256,256,3).permute(0,3,1,2).float()
        marks,crops=self.frames(F.avg_pool2d(raw,4)/255.)
        motion,grip,_=self.decide(marks.reshape(-1,8,8),crops.reshape(-1,8,40),state,step)
        return torch.cat([motion,torch.where(grip[:,None]>=0,1.,-1.)],1)

def offset(obs,y,tick,*,with_rotation=False):
    # At t>0 the previous label gives the actual current cylinder centre
    # in the previous tool frame. Rotate it into the current tool frame.
    import impact_stability as st,multiprocessing as mp,mujoco
    st.init(mp.Lock())
    s=st.base;d=s.data;m=s.model;h=s.ids.hand_body
    addr=m.jnt_qposadr[s.ids.arm_jnt]
    R=np.empty((len(obs),3,3))
    pos=obs[:,48:51].astype(float)
    fk=np.empty_like(pos)
    for j,row in enumerate(obs):
        d.qpos[addr]=row[34:41]
        mujoco.mj_kinematics(m,d)
        R[j]=d.xmat[h].reshape(3,3)
        fk[j]=d.xpos[h]+.103*R[j,:,2]
    assert np.max(np.linalg.norm(pos-fk,axis=1))<2.e-6
    idx=np.flatnonzero(tick>0)
    world=pos[idx-1]+np.einsum('bij,bj->bi',R[idx-1],y[idx-1,:3])
    delta=np.einsum('bji,bj->bi',R[idx],world-pos[idx])
    axis=y[idx,21:24].astype(float)
    axis/=np.linalg.norm(axis,axis=1,keepdims=True)
    answer=np.zeros_like(pos,dtype=np.float32)
    answer[idx]=delta-axis*(axis*delta).sum(1,keepdims=True)
    assert np.max(abs((answer[idx]*axis).sum(1)))<1.e-6
    return (answer,R) if with_rotation else answer

def terms(pred,jaw,rad,u,goal,w,edge,mask):
    def mean(v,wt):return (v*wt).sum()/wt.sum().clamp_min(1.e-8)
    motion=mean(F.smooth_l1_loss(pred,u[:,:6],beta=.2,reduction='none').mean(1),w)
    timing=mean(F.softplus(-u[:,6]*jaw),w*(1.+.4*edge.float()))
    align=mean(F.smooth_l1_loss(rad,goal/.02,beta=.5,reduction='none').mean(1),w*mask.float())
    return motion,timing,align

def train(out,epochs,pilot,*,model_factory=Aligned,initial_dir=None,experiment=None):
    tm=time.time();seed=1181215;torch.manual_seed(seed);torch.set_num_threads(2)
    rng=np.random.default_rng(seed)
    src=out.parent/'forecast115'
    path=getattr(experiment,'pilot_plan',src/'smoke-plan.json') if pilot else src/'plan.json'
    source=initial_dir if initial_dir is not None else src
    plan=read(path);base=source/'catch.pt'
    scratch=getattr(experiment,'from_scratch',False)
    assert plan['pilot']==pilot
    if scratch:
        if initial_dir is not None:raise ValueError('No initial weights for scratch training')
    else:assert digest(base)==read(source/'fit.json')['weights']
    dest=out/'pilot' if pilot else out
    if (dest/'catch.pt').exists() or (dest/'fit.json').exists():
        raise FileExistsError('Choose a new experiment directory. Existing weights are protected.')
    dest.mkdir(exist_ok=True,parents=True)
    net=model_factory()
    if scratch:
        experiment.start_new(net)
    else:
        initial=torch.jit.load(str(base),map_location='cpu').state_dict()
        if experiment is not None:
            initial=experiment.initialize(net,initial)
        missing,extra=net.load_state_dict(initial,strict=initial_dir is not None)
        assert not extra and all(k.split('.')[0] in ('robot','detail','fuse','adjust','obs_mean','obs_scale','mesh') for k in missing)
    net.cuda().eval()
    ns,fit,val,(rgb,x,u,ix,tick,phase,_,raw)=load(src,plan)
    if experiment is not None:
        experiment.prepare(src,plan,ns,rgb)
    if scratch:
        rgb=experiment.compact(rgb)
        torch.cuda.empty_cache()
    bounds=np.cumsum([0,*(ns+H)])
    def ids(order):return torch.as_tensor(np.concatenate([np.arange(bounds[k],bounds[k+1]) for k in order]),device='cuda')
    tr=ids(fit);valid=ids(val)
    rows=ix[tr].unique()
    if not getattr(experiment,'keep_normalization',False):
        net.obs_mean.copy_(x[rows].mean(0));net.obs_scale.copy_(x[rows].std(0).clamp_min(.02))
    obs=x[ix[:,-1]].cpu().numpy()
    target,rot=offset(obs,raw.cpu().numpy(),tick.cpu().numpy(),with_rotation=True)
    goal=torch.from_numpy(target).cuda()
    objective=None
    if hasattr(experiment,'make_objective'):
        objective=experiment.make_objective(plan,ns,fit,val,obs,rot,raw,u,tick,phase)
    if scratch:experiment.bootstrap(net,objective,rgb,x,ix,tick,tr,valid,rot,pilot)
    mask=(tick>0)&(phase<0)
    edge=mask&(u[:,6]!=u[:,6].roll(1))
    w=torch.where(phase<0,.65/(tick-phase).float(),.35/H)
    probe=nn.Linear(128,3 if objective is None else objective.outputs).cuda()
    groups=[net.vision.detector,net.vision.motion,net.head,net.turn,net.detail,net.robot,net.fuse,net.adjust,probe]
    rates=[2.e-6,6.e-6,1.2e-5,4.e-5,5.e-4,4.e-4,4.e-4,6.e-4,8.e-4]
    if hasattr(net,'native'):
        groups.append(net.native);rates.append(5.e-4)
    if hasattr(objective,'initialize_probe'):
        objective.initialize_probe(probe)
        rates=experiment.metadata['rates']
        assert len(groups)==len(rates)
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=r) for m,r in zip(groups,rates)],weight_decay=.01)
    bs=getattr(experiment,'batch_size',16)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(fit)+bs-1)//bs))
    def forward(b,hide=None):
        unique,inv=torch.unique(ix[b],return_inverse=True)
        low=rgb[unique].float()/(255. if scratch else 4080.)
        if experiment is not None and experiment.high:
            marks,crop=net.frames(low,experiment.fetch(unique))
        else:
            marks,crop=net.frames(low)
        obs=x[ix[b]]
        if hide=='extra':obs[:,:,[0,1,4,5,6,7,8,9,*range(14,27),30,31,32,*range(34,48)]]=0
        if hide=='detail':crop=crop*0
        y,jaw,z=net.decide(marks[inv],crop[inv],obs,tick[b])
        return y,jaw,probe(z)
    def losses(b,result):
        pred,jaw,aux=result
        estimate=objective.radial(b,aux) if hasattr(objective,'radial') else aux[:,:3]
        return terms(pred,jaw,estimate,u[b],goal[b],w[b],edge[b],mask[b])
    @torch.no_grad()
    def metric(epoch,hide=None):
        b=valid
        pred,jaw,rad=[torch.cat(v) for v in zip(*(forward(k,hide) for k in b.split(128)))]
        motion,timing,alignment=losses(b,(pred,jaw,rad))
        chase=phase[b]<0;closing=edge[b]&(u[b,6]>0);opening=edge[b]&(u[b,6]<0)
        hit=(jaw>=0)==(u[b,6]>0)
        err=(pred-u[b,:6]).abs()
        estimate=objective.radial(b,rad) if hasattr(objective,'radial') else rad[:,:3]
        d=(estimate*.02-goal[b]).norm(dim=1)*1000
        rec=dict(epoch=epoch,motion=float(motion),timing=float(timing),align=float(alignment),
            action=float(motion+timing),jaw=float(hit[chase].float().mean()),
            close=int(hit[closing].sum()),closes=int(closing.sum()),reopen=int(hit[opening].sum()),
            reopens=int(opening.sum()),xyz=float(err[chase,:3].mean()),turn=float(err[chase,3:].mean()),
            offset_mm=float(d[mask[b]].mean()),at_close_mm=float(d[closing].mean()))
        if objective is not None:
            rec.update(objective.measure(b,pred,rad))
        if hasattr(experiment,'motion_loss'):
            rec['sequence_motion']=float(experiment.motion_loss(pred,u[b],w[b],tick[b],phase[b]))
        assert np.isfinite(list(rec.values())).all()
        print(epoch,hide,'action',round(rec['action'],5),'close',rec['close'],'reopen',rec['reopen'],
              'offset error mm',round(rec['at_close_mm'],2),'seconds',round(time.time()-tm,1),flush=True)
        return rec
    history=[metric(0)];grad={};best=None
    for epoch in range(1,epochs+1):
        order=rng.permutation(fit)
        for j in range(0,len(order),bs):
            if scratch and j%(bs*100)==0:
                print('epoch',epoch,'batch',j//bs,'reserved MiB',torch.cuda.memory_reserved()//2**20,
                      'elapsed',round(time.time()-tm,1),flush=True)
            b=ids(order[j:j+bs])
            result=forward(b)
            motion,timing,align=losses(b,result)
            if hasattr(experiment,'motion_loss'):
                motion=experiment.motion_loss(result[0],u[b],w[b],tick[b],phase[b])
            extra=.25*align if objective is None else objective(b,result[0],result[2],align)
            if hasattr(objective,'decision_loss'):
                timing=timing+objective.decision_loss(b,result[1])
            opt.zero_grad(set_to_none=True)
            if not grad and j==bs:
                modules=[('vision',net.vision.detector),('detail',net.detail),('robot',net.robot)]
                if hasattr(net,'native'):modules.append(('native',net.native))
                for name,module in modules:
                    vv=torch.autograd.grad(motion+timing,list(module.parameters()),retain_graph=True)
                    grad[name]=float(sum(g.square().sum() for g in vv).sqrt())
                if hasattr(objective,'initialize_probe'):
                    for key,module in [('aux_vision',net.vision.detector),('aux_fusion',net.fuse),('aux_head',probe)]:
                        vv=torch.autograd.grad(extra,list(module.parameters()),retain_graph=True)
                        grad[key]=float(sum(g.square().sum() for g in vv).sqrt())
                assert min(grad.values())>0 and np.isfinite(list(grad.values())).all()
                print('action gradients',grad,flush=True)
            (motion+timing+extra).backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(probe.parameters()),2.,error_if_nonfinite=True)
            opt.step();sched.step()
        history.append(metric(epoch))
        if best is None or history[-1]['action']<history[best]['action']:
            best=epoch;weights=copy.deepcopy(net.state_dict());probe_state=copy.deepcopy(probe.state_dict())
    net.load_state_dict(weights);probe.load_state_dict(probe_state)
    if hasattr(objective,'record'):
        with torch.no_grad():
            objective.record(dest,valid,torch.cat([forward(k)[2] for k in valid.split(128)]))
    masked={k:metric(best,k) for k in ['extra','detail']}
    example=getattr(experiment,'example',src/'example.npz')
    with np.load(example) as e:sample=tuple(torch.from_numpy(e[k]) for k in ('rgb','state','step'))
    export(net,sample,dest/'catch.pt')
    check=torch.jit.load(str(dest/'catch.pt'),map_location='cpu')
    assert set(check.state_dict())==set(net.state_dict()) and check(*sample).shape==(1,7)
    info=dict(seed=seed,epochs=epochs,history=history,best=best,masked=masked,grad=grad,train=len(fit),validation=len(val),
        train_windows=len(tr),validation_windows=len(valid),plan=digest(path),source=None if scratch else digest(base),weights=digest(dest/'catch.pt'),
        pilot=pilot,gpu_MB=torch.cuda.max_memory_allocated()//2**20,seconds=time.time()-tm)
    info.update(architecture=type(net).__name__,parameters=sum(p.numel() for p in net.parameters()))
    if experiment is not None:info.update(experiment.metadata)
    write(dest/'fit.json',info);print('done',best,info['weights'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]),int(sys.argv[2]),'--pilot' in sys.argv)
