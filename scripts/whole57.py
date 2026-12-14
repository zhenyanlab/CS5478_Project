from direct52 import *
from models.whole_frame import WholeFrame
from training.whole_frame import WholeHistory
from report53 import verify,paired
import multiprocessing as mp
from functools import lru_cache

def inputs(z):
    # The archive places the complete image on the left and a separate crop on the right.
    return z['images'][:,:,:,:128].copy(),z['proprio'][:,:,:48].copy(),z['y']

def train(root):
    out=root/'whole57';out.mkdir()
    keys=read(root/'policy55/training.json')['keys'];parts=[]
    for name in keys:
        with np.load(root/name) as z:parts.append(inputs(z))
    x,h,y=[torch.as_tensor(np.concatenate(a),device='cuda') for a in zip(*parts)]
    assert len(y)==3083
    torch.manual_seed(57);torch.backends.cuda.matmul.allow_tf32=True
    model=WholeFrame().cuda()
    model.background.copy_(x[:,-1].float().mean(0)/255.)
    model.mean.copy_(h.mean((0,1)));model.scale.copy_(h.std((0,1)).clamp_min(.03))
    opt=torch.optim.AdamW(model.parameters(),lr=.00015);curve=[]
    for epoch in range(45):
        losses=[]
        for idx in torch.randperm(len(y),device='cuda').split(64):
            opt.zero_grad();pred=model(x[idx],h[idx])
            loss=F.smooth_l1_loss(pred[:,:3],y[idx,:3],beta=.1)+.2*F.binary_cross_entropy_with_logits(pred[:,3],(y[idx,3]>0).float())
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(loss.item())
        curve.append(float(np.mean(losses)))
        if epoch%10==0:print(epoch,curve[-1],flush=True)
    model.eval()
    with torch.no_grad():a=torch.cat([model(x[i:i+64],h[i:i+64]) for i in range(0,len(y),64)])
    torch.save(dict(version='whole57',model=model.state_dict()),out/'direct.pt')
    save(out/'training.json',dict(keys=keys,windows=len(y),curve=curve,parameters=sum(p.numel() for p in model.parameters()),
        mae=float((a[:,:3].clip(-1,1)-y[:,:3]).abs().mean()),grip_errors=int(((a[:,3]>=0)!=(y[:,3]>0)).sum())))

@lru_cache(None)
def load(path,device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=True);assert ck['version']=='whole57'
    m=WholeFrame();m.load_state_dict(ck['model']);m.to(device).eval()
    @torch.inference_mode()
    def predict(f):
        a=m(*[torch.as_tensor(f[k],device=device)[None] for k in ('images','proprio')])[0].cpu().numpy()
        a[3]=1 if a[3]>=0 else -1
        return a.clip(-1,1)
    return predict

def group(job):
    root,g,mode=job;torch.set_num_threads(1);out=root/'whole57';test=root/'fresh56'
    folder=out/('actions_'+mode);folder.mkdir(exist_ok=True)
    predict=load(out/'direct.pt');p=test/'test'/str(g);rows=[]
    for c in read(test/'frozen.json'):
        if c['group']!=g:continue
        k=c['id'];r=read(p/'cases.json')[k]
        metrics,_=rollout(st.base,p,r,predict,mode=mode,opening=10,record_path=folder/f'fresh_{g}_{k}.npz',sensor_cls=WholeHistory)
        rows.append(dict(split='fresh',**c,**metrics))
    save(out/f'{mode}_{g}.json',rows)
    return mode,g,len(rows),sum(r['caught'] for r in rows)

def report(root):
    out=root/'whole57';test=root/'fresh56';groups=read(test/'plan.json')['ids'];rows={}
    for mode in ('normal','black'):
        a=sum([read(out/f'{mode}_{g}.json') for g in groups],[])
        assert [{k:r[k] for k in ('group','id','grams')} for r in a]==read(test/'frozen.json')
        verify(out,mode,a);rows[mode]=a
    result={str(g):paired(*[[r for r in rows[m] if not g or r['grams']==g] for m in ('black','normal')]) for g in (0,50,80)}
    result['first_action_changed']=0
    for c in read(test/'frozen.json'):
        path=f"fresh_{c['group']}_{c['id']}.npz"
        with np.load(out/'actions_black'/path) as a,np.load(out/'actions_normal'/path) as b:
            result['first_action_changed']+=int(not np.allclose(a['actions'][0],b['actions'][0]))
    save(out/'summary.json',dict(old='black',new='normal',results=result));print(result)
if __name__=='__main__':
    root=Path(sys.argv[1]);torch.set_num_threads(1)
    if sys.argv[2]=='train':train(root)
    elif sys.argv[2]=='eval':
        jobs=[(root,g,m) for m in ('normal','black') for g in read(root/'fresh56/plan.json')['ids']]
        with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
            for row in pool.imap_unordered(group,jobs):print(row,flush=True)
        report(root)
    else:report(root)
