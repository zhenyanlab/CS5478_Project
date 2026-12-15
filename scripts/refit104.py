"""Limit changes to the action head. Use only stable demonstrations as targets."""
import os,sys,shutil
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(Path(__file__).resolve().parent.parent/'stable103')]
import torch
from torch.nn import functional as F
from stable103_fit import data
from train_active_catch import policy
from pack_position_data import read,write,digest

def balance(fam,seq):
    # Equal total influence per transport, then per demonstration.
    w=1./torch.bincount(seq)[seq].float()
    ids,inv=torch.unique(fam,return_inverse=True)
    total=w.new_zeros(len(ids)).scatter_add_(0,inv,w)
    return w/total[inv]

def error(y,u,late):
    xyz=F.smooth_l1_loss(y[:,:3].tanh(),u[:,:3],beta=.35,reduction='none').mean(1)
    grip=F.binary_cross_entropy_with_logits(y[:,3],(u[:,3]+1)/2,reduction='none')
    return xyz*(2+2*late.float())+grip

def run(out):
    seed=1041214
    torch.manual_seed(seed)
    src=out.parent/'stable103'
    for name in ['selected.json','image_marks.npz','local_states.npz','remote_states.npz']:
        shutil.copyfile(src/name,out/name)
    x,u,fam,seq,tick,part,old=data(out)
    assert part==read(src/'split.json')
    oldfit=read(old/'fit.json')
    assert digest(old/'policy.pt')==oldfit['sha256']
    p=torch.load(old/'policy.pt',map_location='cpu',weights_only=True)
    x=((x-p['mean'].cuda())/p['std'].cuda()).clamp(-6,6)
    net=policy(206).cuda()
    net.load_state_dict(p['weights'])
    net.eval()
    for layer in net[:6]:layer.requires_grad_(False)
    train=torch.isin(fam,fam.new_tensor(part['fit']))
    valid=~train
    w=balance(fam,seq)
    w=w/w[train].mean()
    late=(torch.bincount(seq)[seq]-tick<=2)
    with torch.no_grad():base=net(x)
    dest=out/'anchored'
    dest.mkdir(exist_ok=True)
    opt=torch.optim.AdamW([t for t in net.parameters() if t.requires_grad],lr=1.5e-4,weight_decay=.04)
    log=[];best=float('inf')
    idx=torch.where(train)[0]
    for epoch in range(17):
        if epoch:
            for b in idx[torch.randperm(len(idx),device='cuda')].split(512):
                y=net(x[b]+.025*torch.randn_like(x[b]))
                drift=(y[:,:3].tanh()-base[b,:3].tanh()).square().mean(1)
                drift+=.05*(y[:,3]-base[b,3]).square()
                loss=((error(y,u[b],late[b])+1.5*drift)*w[b]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            y=net(x)
            e=error(y,u,late)
            def avg(v,mask):return float((v[mask]*w[mask]).sum()/w[mask].sum())
            val=avg(e,valid)
            item=dict(epoch=epoch,train=avg(e,train),validation=val,
                      final_xyz_mae=avg((y[:,:3].tanh()-u[:,:3]).abs().mean(1),valid&late))
            log.append(item)
            if val<best:
                chosen=epoch;best=val
                torch.save(dict(mean=p['mean'],std=p['std'],weights={k:v.cpu() for k,v in net.state_dict().items()}),dest/'policy.pt')
    shutil.copyfile(old/'reader.pt',dest/'reader.pt')
    info=dict(mode='anchored',seed=seed,include_motion=True,input_dim=206,chosen=chosen,history=log,
              initial=oldfit['sha256'],sha256=digest(dest/'policy.pt'),reader_sha256=digest(dest/'reader.pt'),
              split_sha256=digest(out/'split.json'),selection_sha256=digest(out/'selected.json'),
              fine_tune_families=len(part['fit']),validation_families=len(part['validation']),
              train_windows=int(train.sum()),validation_windows=int(valid.sum()))
    write(dest/'fit.json',info)
    print(log[0],log[chosen],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
