"""Train one RGB-to-action graph and export it with parameters and normalization."""
import os,sys,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(Path(__file__).resolve().parent.parent/'check104'),
              str(Path(__file__).resolve().parent.parent/'stable103')]
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_active_catch import MotionReader,policy,encode
from stable103_fit import window_indices
from refit104 import balance,error
from pack_position_data import read,write,digest

class PooledReader(MotionReader):
    def heat(self,x):
        return self.detector(x).flatten(2)

class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=PooledReader()
        self.head=policy(206)
        self.register_buffer('mean',torch.zeros(206))
        self.register_buffer('std',torch.ones(206))

    def decisions(self,marks,state,step):
        x=encode(self.vision,marks,state,step)
        return self.head(((x-self.mean)/self.std).clamp(-6,6))

    def forward(self,rgb,state,step):
        # Average integer pixels before scaling. This is exact for every RGB8 sum.
        raw=rgb.reshape(-1,256,256,3).permute(0,3,1,2).float()
        pooled=F.avg_pool2d(raw,4)/255.
        marks=self.vision.marks(pooled).reshape(-1,8,8)
        y=self.decisions(marks,state,step)
        grip=torch.where(y[:,3:]>=0,1.,-1.)
        return torch.cat([y[:,:3].tanh(),grip],1)

def initial(src):
    info=read(src/'fit.json')
    assert digest(src/'reader.pt')==info['reader_sha256'] and digest(src/'policy.pt')==info['sha256']
    model=Joint()
    p=torch.load(src/'policy.pt',map_location='cpu',weights_only=True)
    model.vision.load_state_dict(torch.load(src/'reader.pt',map_location='cpu',weights_only=True))
    model.head.load_state_dict(p['weights'])
    model.mean.copy_(p['mean']);model.std.copy_(p['std'])
    return model

def export(model,sample,dest):
    model=model.eval().cpu()
    with torch.no_grad():
        compiled=torch.jit.trace(model,sample,strict=True)
        tmp=dest.with_suffix('.tmp.pt')
        # Native TorchScript path handling can fail on Unicode Windows paths.
        with tmp.open('wb') as f:
            torch.jit.save(compiled,f)
        with tmp.open('rb') as f:
            loaded=torch.jit.load(f,map_location='cpu').eval()
        torch.testing.assert_close(loaded(*sample),model(*sample))
        tmp.replace(dest)

def data(out):
    src=out.parent/'stable103'
    part=read(src/'split.json');rows=read(src/'selected.json')
    assert digest(src/'split.json')==read(out.parent/'check104/anchored/fit.json')['split_sha256']
    ids=[r[0] for r in rows]
    ns=[int(r[8]) for r in rows]
    fam=np.array([int(r[1]) for r in rows])
    assert all(int(r[13])==80 for r in rows) and len(set(ids))==len(rows)==4688
    assert set(part['fit']).isdisjoint(part['validation']) and set(fam)==set(part['fit']+part['validation'])
    assert set(fam).isdisjoint(j['group'] for j in read(out.parent/'check104/plan.json')['jobs'])
    buf=torch.empty((sum(ns)+7*len(ns),3,64,64),device='cuda',dtype=torch.int16)
    offset=0
    for k in range(0,len(rows),256):
        with np.load(out/f'rgb{k:04}.npz') as f:
            assert f['ids'].tolist()==ids[k:k+256]
            x=f['sums']
            assert len(x)==sum(n+7 for n in ns[k:k+256]) and x.dtype==np.int16 and 0<=x.min()<=x.max()<=4080
            buf[offset:offset+len(x)].copy_(torch.from_numpy(x));offset+=len(x)
    assert offset==len(buf)
    pairs={}
    for side in ['local','remote']:
        with np.load(src/(side+'_states.npz')) as d:
            obs=d['obs'];act=d['actions'];a=b=0
            for key,n in zip(d['ids'],d['n'],strict=True):
                assert key not in pairs
                pairs[key]=obs[a:a+n+7],act[b:b+n];a+=n+7;b+=n
            assert a==len(obs) and b==len(act)
    assert set(pairs)==set(ids) and all(len(pairs[k][1])==n for k,n in zip(ids,ns))
    state,u=[torch.from_numpy(np.concatenate(val)).cuda() for val in zip(*(pairs[key] for key in ids))]
    index=torch.tensor(window_indices(ns),device='cuda')
    tick=torch.tensor(np.concatenate([np.arange(n) for n in ns]),device='cuda')
    seq=torch.tensor(np.repeat(np.arange(len(ns)),ns),device='cuda')
    family=torch.tensor(np.repeat(fam,ns),device='cuda')
    assert len(buf)==len(state)==60225 and u.shape==(27409,4)
    assert torch.allclose(state[index[tick>0,-1]][:,[27,28,29,33]],u[torch.where(tick>0)[0]-1],atol=1e-6)
    valid=np.isin(fam,part['validation'])
    return buf,state,index,u,tick,seq,family,valid

def train(out):
    seed=1051214
    torch.set_num_threads(2);torch.manual_seed(seed)
    src=out.parent/'check104/anchored'
    model=initial(src).cuda()
    # Disable dropout to keep the pretrained control mapping stable. All layers train.
    model.eval()
    start={k:v.detach().cpu().clone() for k,v in model.named_parameters()}
    print('device',torch.cuda.get_device_name(0),flush=True)
    rgb,state,index,u,tick,seq,fam,valid=data(out)
    print('input',rgb.shape,u.shape,flush=True)
    sample=(torch.from_numpy(np.load(out/'sample.npy'))[None],state[index[:1]].cpu(),tick[:1].cpu())
    assert torch.equal(F.avg_pool2d(sample[0][0].permute(0,3,1,2).float(),4)*16,rgb[:8].cpu())
    np.savez(out/'example.npz',rgb=sample[0].numpy(),state=sample[1].numpy(),step=sample[2].numpy())
    trainmask=~torch.from_numpy(valid).cuda()[seq]
    w=balance(fam,seq);w=w/w[trainmask].mean()
    late=torch.bincount(seq)[seq]-tick<=2
    parts=dict(vision=model.vision.detector,motion=model.vision.motion,action=model.head)
    opt=torch.optim.AdamW([dict(params=p.parameters(),lr=lr) for p,lr in zip(parts.values(),[.000025,.00004,.000065])],weight_decay=.01)
    log=[];best=float('inf');t=time.time();grad={};trainids=np.flatnonzero(~valid)
    ids=[np.flatnonzero(seq.cpu().numpy()==j) for j in range(len(valid))]
    rng=np.random.default_rng(seed)
    def forward(b):
        # Reuse the CNN result across adjacent windows in the same batch only.
        unique,local=torch.unique(index[b],return_inverse=True)
        marks=model.vision.marks(rgb[unique].float()/4080.)
        return model.decisions(marks[local],state[index[b]],tick[b])
    @torch.no_grad()
    def runset(groups):
        dest=torch.empty_like(u)
        for i in range(0,len(groups),16):
            b=torch.as_tensor(np.concatenate([ids[j] for j in groups[i:i+16]]),device='cuda')
            dest[b]=forward(b)
        return dest
    baseline=runset(np.arange(len(valid)))
    assert torch.isfinite(baseline).all()
    mask=~trainmask
    def validate(y,epoch,train_loss):
        e=error(y[mask],u[mask],late[mask])
        val=float((e*w[mask]).sum()/w[mask].sum())
        last=mask&late
        mae=float((y[last,:3].tanh()-u[last,:3]).abs().mean())
        item=dict(epoch=epoch,validation=val,late_mae=mae,train=train_loss,elapsed=round(time.time()-t,2))
        log.append(item);print(item,flush=True)
        return val
    validate(baseline,0,None)
    for epoch in range(1,9):
        order=rng.permutation(trainids)
        total=0
        for i in range(0,len(order),16):
            b=torch.as_tensor(np.concatenate([ids[j] for j in order[i:i+16]]),device='cuda')
            assert trainmask[b].all()
            y=forward(b)
            action=error(y,u[b],late[b])
            drift=(y[:,:3].tanh()-baseline[b,:3].tanh()).square().mean(1)+.05*(y[:,3]-baseline[b,3]).square()
            loss=((action+1.5*drift)*w[b]).mean()
            opt.zero_grad(set_to_none=True)
            if not grad:
                # Isolate the action error. No auxiliary or anchoring loss in this check.
                for name,p in parts.items():
                    gs=torch.autograd.grad((action*w[b]).mean(),list(p.parameters()),retain_graph=True)
                    grad[name]=float(sum(g.square().sum() for g in gs).sqrt())
                assert all(np.isfinite(v) and v>0 for v in grad.values())
                print('action gradients',grad,flush=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=float((action.detach()*w[b]).sum())
        val=validate(runset(np.flatnonzero(valid)),epoch,total/int(trainmask.sum()))
        if val<best:
            best=val;chosen=epoch
            saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-chosen>=3:break
    model.load_state_dict(saved)
    changes={k:float((v-start[k]).abs().max()) for k,v in saved.items() if k in start}
    assert min(changes.values())>0
    export(model,sample,out/'catch.pt')
    write(out/'fit.json',dict(seed=seed,chosen=chosen,history=log,gradients=grad,updates=changes,
          train_windows=int(trainmask.sum()),valid_windows=int(mask.sum()),source=digest(src/'policy.pt'),
          selection=digest(out.parent/'stable103/selected.json'),weights=digest(out/'catch.pt')))
    print('exported',chosen,digest(out/'catch.pt'),flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))
