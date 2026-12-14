"""Paired frozen visual encoder experiment. Only the last six channels vary in the main comparison."""
from direct52 import *
from state56 import truth
from report53 import verify,paired
import multiprocessing as mp
from functools import lru_cache
MODES=('vision','plus','state')

def encoder(root):
    m=CylinderFusionPolicy()
    m.load_state_dict(torch.load(root/'direct52/direct.pt',map_location='cpu',weights_only=True)['model'])
    m.out=torch.nn.Identity()
    return m.cuda().eval()

def mask(x,mode):
    x=x.clone()
    if mode=='vision':x[:,-6:]=0
    elif mode=='state':
        x[:,:128]=0
        x[:,128:-6].reshape(-1,8,60)[:,:,48:]=0
    elif mode not in ('plus','wide'):raise ValueError(mode)
    return x

def head(mode='plus'):
    width=384 if mode=='wide' else 192
    return torch.nn.Sequential(torch.nn.Linear(614,width),torch.nn.SiLU(),torch.nn.Linear(width,width//2),
                               torch.nn.SiLU(),torch.nn.Linear(width//2,4)).cuda()

def stats(v):return np.percentile(v,[50,90,99]).tolist()

def train(root,modes=MODES):
    out=root/'diag56';m=encoder(root);parts=[];meta=[];black=0
    names=read(root/'policy55/training.json')['keys']
    assert read(root/'fresh56/frozen.json')
    for i,name in enumerate(names):
        with np.load(root/name) as z,np.load(out/f'{i}.npz') as data:
            assert str(data['name'])==name
            h=z['proprio'];im=z['images'];y=z['y'];rows=data['rows']
            assert len(rows)==len(y)==len(h)==len(im)
            np.testing.assert_array_equal(im[1:,:-1],im[:-1,1:])
            black+=int((~im[:,-1].any(axis=(1,2,3))).sum())
            with torch.no_grad():e=m(torch.as_tensor(im,device='cuda'),torch.as_tensor(h,device='cuda')).cpu().numpy()
            parts.append((np.c_[e,h.reshape(len(h),-1),rows[:,:6]],y))
            meta.append(np.c_[h[:,-1],rows,np.arange(len(h))])
    x,y=[torch.as_tensor(np.concatenate(a),dtype=torch.float32,device='cuda') for a in zip(*parts)]
    assert len(x)==3083 and torch.isfinite(x).all()
    a=np.concatenate(meta);vis=a[:,53]>0;uv=a[:,48:50]*512-.5;err=np.linalg.norm(uv-a[:,66:68],axis=1)
    clipped=np.abs((a[:,:60]-m.mean.cpu().numpy())/m.scale.cpu().numpy())>10
    report=dict(sequences=len(names),windows=len(x),black=black,invisible=int((~vis).sum()),
                centroid_px=stats(err[vis]),stale_mm=stats(a[:,68]*1000),
                clipped_counts=clipped.sum(0).tolist(),early_centroid_px=stats(err[vis&(a[:,-1]<3)]))
    save(out/'inputs.json',report);print(report,flush=True)
    mu=x.mean(0);sd=x.std(0).clamp_min(.03);x=((x-mu)/sd).clamp(-10,10)
    # Give current relative geometry a direct path, with identical scaling and dimensions in every arm.
    x[:,-6:]*=5
    fit={}
    for mode in modes:
        torch.manual_seed(56);model=head(mode);opt=torch.optim.AdamW(model.parameters(),lr=.001)
        v=mask(x,mode);curve=[]
        for epoch in range(80):
            losses=[]
            for idx in torch.randperm(len(y),device='cuda').split(96):
                opt.zero_grad();pred=model(v[idx])
                loss=F.smooth_l1_loss(pred[:,:3],y[idx,:3],beta=.1)+.2*F.binary_cross_entropy_with_logits(pred[:,3],(y[idx,3]>0).float())
                loss.backward();opt.step();losses.append(loss.item())
            curve.append(float(np.mean(losses)))
        assert np.isfinite(curve).all()
        torch.save(dict(mode=mode,model=model.state_dict(),mu=mu,sd=sd,curve=curve),out/(mode+'.pt'))
        print(mode,curve[-1],flush=True)
    for mode in (*MODES,'wide'):
        path=out/(mode+'.pt')
        if not path.exists():continue
        model=head(mode);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['model'])
        with torch.no_grad():pred=model(mask(x,mode))
        fit[mode]=dict(parameters=sum(p.numel() for p in model.parameters()),
            normalized_mae=float((pred[:,:3].clip(-1,1)-y[:,:3]).abs().mean()),
            grip_errors=int(((pred[:,3]>=0)!=(y[:,3]>0)).sum()))
    save(out/'fit.json',fit)

@lru_cache(None)
def predictor(root,mode):
    torch.set_num_threads(1);out=root/'diag56'
    m=encoder(root) if mode!='state' else None
    ck=torch.load(out/(mode+'.pt'),map_location='cuda',weights_only=True)
    assert ck['mode']==mode
    net=head(mode);net.load_state_dict(ck['model']);net.eval()
    @torch.inference_mode()
    def run(f):
        h=torch.as_tensor(f['proprio'],device='cuda')[None]
        e=m(torch.as_tensor(f['images'],device='cuda')[None],h) if m else h.new_zeros((1,128))
        gt=h.new_zeros((1,6)) if mode=='vision' else torch.as_tensor(f['diagnostic'],device='cuda',dtype=h.dtype)[None]
        x=((torch.cat([e,h.flatten(1),gt],1)-ck['mu'])/ck['sd']).clamp(-10,10);x[:,-6:]*=5
        z=mask(x,mode)
        def action(v):
            a=net(v)[0].cpu().numpy();a[3]=1 if a[3]>=0 else -1
            return a.clip(-1,1)
        a=action(z);z[:,-6:]=0
        return a,float(np.abs(a-action(z)).max())
    return run

def group(job):
    root,g,mode=job;out=root/'diag56';test=root/'fresh56';p=test/'test'/str(g)
    folder=out/('actions_'+mode);folder.mkdir(exist_ok=True)
    run=predictor(root,mode);rows=[]
    for c in read(test/'frozen.json'):
        if c['group']!=g:continue
        k=c['id'];r=read(p/'cases.json')[k];delta=[]
        def predict(f):
            a,d=run(f);delta.append(d);return a
        metrics,_=rollout(st.base,p,r,predict,opening=10,record_path=folder/f'fresh_{g}_{k}.npz',
                          extra_state=None if mode=='vision' else truth)
        rows.append(dict(split='fresh',**c,**metrics,first_action_delta=delta[0]))
    save(out/f'{mode}_{g}.json',rows)
    return mode,g,len(rows),sum(r['caught'] for r in rows)

def report(root):
    out=root/'diag56';test=root/'fresh56';cfg=read(test/'plan.json');frozen=read(test/'frozen.json')
    assert cfg['seed']==56000 and set(cfg['ids'])==set(cfg['test_groups'])
    results={};summary={}
    for mode in ((*MODES,'wide') if (out/'wide.pt').exists() else MODES):
        rows=sum([read(out/f'{mode}_{g}.json') for g in cfg['ids']],[])
        assert [{k:r[k] for k in ('group','id','grams')} for r in rows]==frozen
        verify(out,mode,rows);results[mode]=rows
        delta=[r['first_action_delta'] for r in rows]
        assert (max(delta)==0)==(mode=='vision')
        summary[mode]=dict(n=len(rows),caught=sum(r['caught'] for r in rows),
            first_action_delta_median=float(np.median(delta)),early_distance_mm=float(np.median([r['distance_mm_early'] for r in rows])),
            contacted=sum(r['peak_bilateral_ms']>0 for r in rows),peak100ms=sum(r['peak_bilateral_ms']>=100 for r in rows),
            by_mass={str(g):paired(*[[r for r in results[m] if r['grams']==g] for m in ('vision',mode)]) for g in (50,80)})
    save(out/'summary.json',summary);print(summary)
if __name__=='__main__':
    root=Path(sys.argv[1]);mode=sys.argv[2]
    if mode=='train':train(root)
    elif mode in ('eval','wide'):
        if mode=='wide':train(root,('wide',))
        jobs=[(root,g,m) for m in (('wide',) if mode=='wide' else MODES) for g in read(root/'fresh56/plan.json')['ids']]
        with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
            for row in pool.imap_unordered(group,jobs):print(row,flush=True)
        report(root)
    else:report(root)
