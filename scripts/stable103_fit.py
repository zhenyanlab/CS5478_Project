"""Train the same causal 206-input policy on the audited stable trajectories only."""
from pathlib import Path
import sys,shutil
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts')]
import numpy as np
import torch
from pack_position_data import digest,read,write
from train_active_catch import MotionReader,encode,objective,policy

SEED=1031214
def split(families):
    fam=np.unique(families)
    assert len(fam)>=10
    valid=set(np.random.default_rng(SEED).permutation(fam)[:round(.1*len(fam))].tolist())
    return set(fam.tolist())-valid,valid

def window_indices(lengths):
    start=0;ids=[]
    for n in lengths:
        if n<1:raise ValueError("empty trajectory")
        ids.append(start+np.arange(n)[:,None]+np.arange(8))
        start+=n+7
    return np.concatenate(ids)

@torch.no_grad()
def data(out):
    rows=read(out/'selected.json')
    ids=[r[0] for r in rows]
    family=[int(r[1]) for r in rows]
    count=[int(r[8]) for r in rows]
    assert len(ids)==len(set(ids))==4688 and len(set(family))==579 and sum(count)==27409
    source=out.parent/'motion95/legacy'
    cfg=read(source/'fit.json')
    reader=MotionReader().cuda().eval()
    reader.load_state_dict(torch.load(source/'reader.pt',map_location='cpu',weights_only=True))
    with np.load(out/'image_marks.npz') as d:
        assert d['ids'].tolist()==ids and str(d['reader_sha'])==digest(source/'reader.pt')==cfg['reader_sha256']
        marks=torch.from_numpy(d['marks']).cuda()
    pairs={}
    for name in ['local','remote']:
        with np.load(out/(name+'_states.npz')) as d:
            x,y=d['obs'],d['actions']
            j=k=0
            for key,n in zip(d['ids'],d['n'],strict=True):
                assert key not in pairs
                pairs[key]=(x[j:j+n+7],y[k:k+n]);j+=n+7;k+=n
            assert j==len(x) and k==len(y)
    assert set(pairs)==set(ids)
    assert all(len(pairs[key][1])==n for key,n in zip(ids,count))
    robot,target=[torch.from_numpy(np.concatenate(a)).cuda() for a in zip(*(pairs[key] for key in ids))]
    ix=torch.tensor(window_indices(count),device='cuda')
    ticks=torch.tensor(np.concatenate([np.arange(n) for n in count]),device='cuda')
    assert len(robot)==len(marks)==int(ix.max())+1
    assert torch.allclose(robot[ix[ticks>0,-1]][:,[27,28,29,33]],target[torch.where(ticks>0)[0]-1],atol=1e-6)
    x=encode(reader,marks[ix],robot[ix],ticks)
    assert x.shape==(len(target),206) and torch.isfinite(x).all() and torch.isfinite(target).all()
    blind={r['group'] for r in read(out.parent/'motion95/blind_results.json')['rows']}
    fit,val=split(family)
    assert len(blind)==480 and not (set(family)&blind) and not fit&val
    part=dict(fit=sorted(fit),validation=sorted(val),blind=sorted(blind))
    write(out/'split.json',part)
    print('scenes',len(fit),len(val),'windows',len(x),'device',torch.cuda.get_device_name(0),flush=True)
    return x,target,torch.tensor(np.repeat(family,count),device='cuda'),torch.tensor(np.repeat(np.arange(len(ids)),count),device='cuda'),ticks,part,source

def learn(x,y,fam,seq,tick,splitinfo,full=False,epochs=48,regular=False):
    torch.manual_seed(SEED)
    train=torch.ones_like(fam,dtype=torch.bool) if full else torch.isin(fam,fam.new_tensor(splitinfo['fit']))
    valid=~train
    mu=x[train].mean(0);sd=x[train].std(0).clamp_min(.01)
    z=((x-mu)/sd).clamp(-6,6)
    net=policy(x.size(1)).cuda()
    if regular:net[3].p=.35
    opt=torch.optim.AdamW(net.parameters(),lr=.00065 if regular else .0015,weight_decay=.06 if regular else .01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,48,eta_min=.00005)
    idx=torch.where(train)[0]
    # Balance trajectories, matching the previous action objective.
    weights=1./torch.bincount(seq)[seq].float()
    weights/=weights[train].mean()
    balance=weights.clone()
    if regular:
        _,inv=torch.unique(fam,return_inverse=True)
        mass=torch.zeros(int(inv.max())+1,device=x.device).scatter_add_(0,inv,weights)
        balance=weights/mass[inv]
        balance/=balance[train].mean()
    history=[];best=float('inf');chosen=None
    for epoch in range(1,epochs+1):
        net.train()
        for batch in idx[torch.randperm(len(idx),device='cuda')].split(512):
            h=z[batch];target=y[batch]
            if regular:
                h=torch.nn.functional.dropout(h+.04*torch.randn_like(h),p=.12)
                target=target.clone();target[:,3]*=.94
            loss=(objective(net(h),target)*balance[batch]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            pred=net(z);err=objective(pred,y)
            report=dict(epoch=epoch,train=float((err[train]*weights[train]).mean()))
            if not full:
                val=float((err[valid]*weights[valid]).sum()/weights[valid].sum())
                report.update(validation=val,xyz_mae=float((pred[valid,:3].tanh()-y[valid,:3]).abs().mean()),
                    grip_accuracy=float(((pred[valid,3]>=0)==(y[valid,3]>0)).float().mean()),
                    first_xyz_mae=float((pred[valid&(tick==0),:3].tanh()-y[valid&(tick==0),:3]).abs().mean()))
                if val<best:best=val;chosen=epoch
            history.append(report)
        if epoch==1 or epoch%8==0 or epoch==epochs:print('final' if full else 'selection',report,flush=True)
    return dict(mean=mu.cpu(),std=sd.cpu(),weights={k:v.detach().cpu() for k,v in net.state_dict().items()}),history,chosen

def fit(out,regular=False):
    torch.set_num_threads(1)
    x,y,fam,seq,tick,part,src=data(out)
    _,log,chosen=learn(x,y,fam,seq,tick,part,regular=regular)
    assert chosen
    print('selected',log[chosen-1],flush=True)
    weights,history,_=learn(x,y,fam,seq,tick,part,True,chosen,regular=regular)
    dest=out/('balanced' if regular else 'stable');dest.mkdir(exist_ok=True)
    torch.save(weights,dest/'policy.pt')
    shutil.copyfile(src/'reader.pt',dest/'reader.pt')
    info=dict(mode=dest.name,seed=SEED,include_motion=True,input_dim=206,chosen=chosen,
              training_sequences=4688,training_families=579,train_windows=len(y),selection_history=log,history=history,
              selection_validation_windows=int(torch.isin(fam,fam.new_tensor(part['validation'])).sum()),
              sha256=digest(dest/'policy.pt'),reader_sha256=digest(dest/'reader.pt'),
              selection_sha256=digest(out/'selected.json'),split_sha256=digest(out/'split.json'))
    assert info['sha256']!=digest(src/'policy.pt')
    write(dest/'fit.json',info)
    print('saved',info['sha256'],flush=True)
if __name__=='__main__':fit(Path(sys.argv[1]),'--regular' in sys.argv)
