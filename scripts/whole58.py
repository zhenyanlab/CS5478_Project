"""256 full-frame paired benchmark, same 45 epochs and effective batch size as whole57."""
from whole57 import *
from training.whole_frame import WholeHistory256

def dataset(root):
    names=read(root/'whole57/training.json')['keys'];frames=[];indices=[];states=[];labels=[];errors=[];offset=0
    for i,name in enumerate(names):
        with np.load(root/'whole58/data'/f'{i}.npz') as z:
            assert str(z['name'])==name
            x,h,y=z['frames'],z['proprio'],z['y']
            assert x.shape==(len(y)+7,256,256,3) and x.dtype==np.uint8 and h.shape==(len(y),8,48)
            np.testing.assert_allclose(np.diff(z['times']),.02,atol=1e-9)
            with np.load(root/name) as src:
                np.testing.assert_array_equal(src['proprio'][:,:,:48],h)
                np.testing.assert_array_equal(src['y'],y)
            frames.append(x);states.append(h);labels.append(y);errors.append(z['errors'])
            indices.append(offset+np.arange(len(y))[:,None]+np.arange(8));offset+=len(x)
    err=np.concatenate(errors)
    stats=dict(frames=offset,mean_abs_128=float(err[:,0].mean()),max_frame_mae=float(err[:,0].max()),
               max_abs_128=int(err[:,1].max()),exact_frames=int((err[:,2]==0).sum()))
    print(stats,flush=True);save(root/'whole58/render.json',stats)
    return [torch.from_numpy(np.concatenate(a)) for a in (frames,indices,states,labels)]

def train256(root):
    out=root/'whole58';assert not (out/'direct.pt').exists()
    x,idx,h,y=dataset(root);assert len(y)==3083
    device='cuda';torch.manual_seed(57);torch.backends.cuda.matmul.allow_tf32=True
    m=WholeFrame(256).to(device)
    background=sum(x[b].float().sum(0) for b in idx[:,-1].split(32))/len(y)/255.
    m.background.copy_(background);m.mean.copy_(h.mean((0,1)));m.scale.copy_(h.std((0,1)).clamp_min(.03))
    opt=torch.optim.AdamW(m.parameters(),lr=.00015,fused=True);curve=[]
    def forward(b):return m(x[idx[b]].to(device),h[b].to(device))
    for epoch in range(45):
        losses=[]
        for batch in torch.randperm(len(y),device=device).cpu().split(64):
            opt.zero_grad(set_to_none=True);total=0.
            for b in batch.split(16):
                pred=forward(b);target=y[b].to(device)
                loss=F.smooth_l1_loss(pred[:,:3],target[:,:3],beta=.1)+.2*F.binary_cross_entropy_with_logits(pred[:,3],(target[:,3]>0).float())
                weighted=loss*(len(b)/len(batch));weighted.backward();total+=weighted.item()
            assert np.isfinite(total)
            torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(total)
        curve.append(float(np.mean(losses)));print(epoch+1,curve[-1],flush=True)
        if (epoch+1)%5==0:torch.save(dict(epoch=epoch+1,model=m.state_dict(),curve=curve),out/'progress.pt')
    m.eval()
    with torch.no_grad():a=torch.cat([forward(b).cpu() for b in torch.arange(len(y)).split(16)])
    torch.save(dict(version='whole58',model=m.state_dict()),out/'direct.pt')
    save(out/'training.json',dict(keys=read(root/'whole57/training.json')['keys'],windows=len(y),curve=curve,
        parameters=sum(p.numel() for p in m.parameters()),mae=float((a[:,:3].clip(-1,1)-y[:,:3]).abs().mean()),
        grip_errors=int(((a[:,3]>=0)!=(y[:,3]>0)).sum())))

@lru_cache(None)
def load256(path):
    ck=torch.load(path,map_location='cpu',weights_only=True);assert ck['version']=='whole58'
    m=WholeFrame(256);m.load_state_dict(ck['model']);m.eval()
    @torch.inference_mode()
    def run(f):
        a=m(*[torch.as_tensor(f[k])[None] for k in ('images','proprio')])[0].numpy()
        a[3]=1 if a[3]>=0 else -1
        return a.clip(-1,1)
    return run

def group256(job):
    root,g,mode=job;torch.set_num_threads(1);out=root/'whole58';test=root/'fresh56'
    folder=out/('actions_'+mode);folder.mkdir(exist_ok=True)
    predict=load256(out/'direct.pt');p=test/'test'/str(g);rows=[]
    for c in read(test/'frozen.json'):
        if c['group']!=g:continue
        k=c['id'];r=read(p/'cases.json')[k]
        def run(f):
            if g==17 and k==3 and mode=='normal' and not run.saved:
                from PIL import Image
                np.testing.assert_array_equal(f['images'][-1],np.asarray(Image.open(root/'whole57/frames/17_3_256.png')))
                with np.load(root/'whole57/input_17_3/window.npz') as old:
                    np.testing.assert_array_equal(f['proprio'],old['proprio'])
                np.savez_compressed(out/'window_17_3.npz',**f)
                Image.fromarray(np.concatenate(f['images'],axis=1)).save(out/'history.png')
                run.saved=True
            return predict(f)
        run.saved=False
        metrics,_=rollout(st.base,p,r,run,mode=mode,opening=10,record_path=folder/f'fresh_{g}_{k}.npz',sensor_cls=WholeHistory256)
        rows.append(dict(split='fresh',**c,**metrics))
    save(out/f'{mode}_{g}.json',rows)
    return mode,g,len(rows),sum(r['caught'] for r in rows)

def report256(root):
    test=root/'fresh56';groups=read(test/'plan.json')['ids'];rows={}
    for size,folder in [(128,'whole57'),(256,'whole58')]:
        out=root/folder
        for mode in ('normal','black'):
            a=sum([read(out/f'{mode}_{g}.json') for g in groups],[])
            assert [{k:r[k] for k in ('group','id','grams')} for r in a]==read(test/'frozen.json')
            verify(out,mode,a);rows[size,mode]=a
    result={}
    for mode in ('normal','black'):
        result[mode]={str(g):paired(*[[r for r in rows[s,mode] if not g or r['grams']==g] for s in (128,256)]) for g in (0,50,80)}
        result[mode]['bilateral_trials']=[sum(r['peak_bilateral_ms']>0 for r in rows[s,mode]) for s in (128,256)]
    result['old']=128;result['new']=256
    save(out/'summary.json',result);print(result)

if __name__=='__main__':
    root=Path(sys.argv[1]);torch.set_num_threads(2)
    if sys.argv[2]=='train-stream':
        from train_stream58 import main
        main([str(root),*sys.argv[3:]])
    elif sys.argv[2]=='train':train256(root)
    elif sys.argv[2]=='eval':
        jobs=[(root,g,m) for m in ('normal','black') for g in read(root/'fresh56/plan.json')['ids']]
        with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
            for row in pool.imap_unordered(group256,jobs):print(row,flush=True)
        report256(root)
    else:report256(root)
