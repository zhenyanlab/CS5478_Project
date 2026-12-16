"""Supervised correction of a single V139 policy, no rewards or extra deployed models."""
import sys,io,time,copy,zipfile,hashlib,json
from pathlib import Path
from train123 import NativePolicy,xy,torch,np,F
from train118 import export,digest,write,read
from concurrent.futures import ThreadPoolExecutor
SOURCE='4fc4afacab43fd8d2bea63aaab92a98a91bf15bfc5b5fd6876952ba07bcdf44e'
RATES=[1.e-6,3.e-6,8.e-6,1.e-5,4.e-5,3.e-5,2.e-5,4.e-5,4.e-5]
SEED=140531
EPOCHS=4

def indices(n,begin):
    if not 0<=begin<n:raise ValueError('empty expert suffix')
    tick=np.arange(begin,n+10)
    return tick[:,None]+np.arange(8),tick,tick-n

def old_batch(job):
    root,group,ids,geo=job
    k,side,h=group
    ids_here=[109000000+k+i for i in range(25)]
    if ids.isdisjoint(ids_here):return []
    path=root/'forecast115'/side/f'{k}.npz'
    assert digest(path)==h
    with np.load(root/'native123'/path.name) as z,np.load(path) as f:
        rows=f['audit'];obs=f['obs'];u=f['u'];states=f['sha']
        np.testing.assert_array_equal(z['ids'],ids_here)
        np.testing.assert_array_equal(z['centers'],xy(obs))
        lo=z['low'].cumsum(0,dtype=np.uint8)
        hi=z['tile'].cumsum(0,dtype=np.uint8)
        assert hashlib.sha256(lo.tobytes()+hi.tobytes()).hexdigest()==str(z['checksum'])
    off=j=0;data=[]
    for i,row in enumerate(rows):
        ident,n=int(row[0]),int(row[1])
        assert ident==ids_here[i]
        if ident in ids:
            data.append(dict(ident=ident,n=n,begin=0,state=str(states[i]),
                obs=obs[off:off+n+17].copy(),u=u[j:j+n+10].copy(),
                low=lo[off:off+n+17].copy(),tile=hi[off:off+n+17].copy()))
            if geo is not None:
                c=np.zeros((n+10,13),np.float32)
                for k in range(max(n-3,0),n):c[k]=geo[ident,k]
                data[-1]['contact']=c
        off+=n+17;j+=n+10
    assert off==len(lo)==len(hi)==len(obs) and j==len(u)
    return data

def load(root,base,pilot,*,geometry=True):
    plan=read(root/'forecast115/plan.json')
    assert digest(root/'forecast115/plan.json')==base['plan']
    hold=set(plan['validation'])
    allids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
    bundle=root/'mt140'/('cache-40.zip' if pilot else 'cache-500.zip')
    samples=[]
    with zipfile.ZipFile(bundle) as z:
        manifest=json.loads(z.read('manifest.json'))
        for row in manifest:
            ident=row['id'];blob=z.read(f'{ident}.npz')
            assert row['ok'] and row['replayed'] and hashlib.sha256(blob).hexdigest()==row['cache']
            with np.load(io.BytesIO(blob)) as f:
                d={key:f[key] for key in f.files if geometry or key!='contact'}
            assert str(d['state'])==row['state'] and int(d['begin'])==row['begin']>0
            assert int(d['ident'])==ident and int(d['n'])==row['steps']
            samples.append(d)
    corrected={r['id'] for r in manifest}
    assert len(samples)==len(corrected)>0 and corrected<=allids-hold
    rng=np.random.default_rng(SEED)
    rehearsal=set(rng.choice(sorted(allids-hold-corrected),40 if pilot else 1800,replace=False).tolist())
    if pilot:hold=set(sorted(hold)[:12])
    geo={} if geometry else None
    for name in (['local','remote'] if geometry else []):
        with np.load(root/'contact124'/f'{name}.npz') as a:
            v=a['rows']
            assert hashlib.sha256(v.tobytes()).hexdigest()==str(a['digest'])
            for row in v:geo[int(row[0]),int(row[1])]=row[2:]
    with ThreadPoolExecutor(4) as pool:
        for data in pool.map(old_batch,[(root,g,rehearsal|hold,geo) for g in plan['batches']]):samples.extend(data)
    ids=[int(d['ident']) for d in samples]
    assert set(ids)==corrected|rehearsal|hold
    assert len(ids)==len(set(ids))==len(set(str(d['state']) for d in samples))
    print('verified disjoint releases',len(corrected),len(rehearsal),len(hold),flush=True)
    return samples,ids,hold,digest(bundle)

def rotations(states):
    import impact_stability as st,multiprocessing as mp,mujoco
    st.init(mp.Lock());s=st.base;d=s.data;m=s.model;h=s.ids.hand_body
    index=m.jnt_qposadr[s.ids.arm_jnt]
    rot=np.empty((len(states),3,3))
    for i,x in enumerate(states):
        d.qpos[index]=x[34:41]
        mujoco.mj_kinematics(m,d)
        rot[i]=d.xmat[h].reshape(3,3)
        assert np.linalg.norm(x[48:51]-d.xpos[h]-.103*rot[i,:,2])<2e-6
    return rot

def action_losses(p,jaw,u,w,edge):
    """Six continuous commands and one binary command, for both fit and validation."""
    def mean(z,wt):return (z*wt).sum()/wt.sum()
    motion=mean(F.smooth_l1_loss(p,u[:,:6],beta=.2,reduction='none').mean(1),w)
    timing=mean(F.softplus(-u[:,6]*jaw),w*(1.+.4*edge.float()))
    return motion,timing

def train(root,pilot=False,*,simple=False):
    start=time.monotonic();torch.manual_seed(SEED);torch.set_num_threads(2)
    rng=np.random.default_rng(SEED)
    run='simple141' if simple else 'repair140'
    out=root/run
    if pilot:out=out/'pilot'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'catch.pt').exists() or (out/'fit.json').exists():raise FileExistsError(out)
    src=root/'track139';base=read(src/'fit.json')
    assert digest(src/'catch.pt')==base['weights']==SOURCE
    net=NativePolicy().eval()
    net.load_state_dict(torch.jit.load(str(src/'catch.pt'),map_location='cpu').state_dict(),strict=True)
    net.cuda()
    samples,ids,hold,cache=load(root,base,pilot,geometry=not simple)
    valid=np.array([i for i,k in enumerate(ids) if k in hold])
    fit=np.array([i for i,k in enumerate(ids) if k not in hold])
    corrected=[];windows=[];bounds=[0];offset=0;excluded=0
    for i,d in enumerate(samples):
        n,j=int(d['n']),int(d['begin'])
        assert d['obs'].shape==(n+17,54) and d['u'].shape==(n+10,7)
        assert np.isfinite(d['obs']).all() and np.abs(d['u']).max()<=1
        np.testing.assert_allclose(d['obs'][8:,27:34],d['u'][:-1],atol=1e-6)
        idx,tick,phase=indices(n,j)
        if j:corrected.append(i);excluded+=j
        weight=np.where(phase<0,.65/(n-j),.35/10)
        windows.append((idx+offset,tick,phase,d['u'][j:],weight))
        bounds.append(bounds[-1]+len(tick));offset+=len(d['obs'])
    assert set(corrected)<=set(fit)
    def join(key):return torch.from_numpy(np.concatenate([d[key] for d in samples])).cuda()
    rgb,tile,x=join('low'),join('tile'),join('obs').float()
    ix,tick,phase,u,w=[torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*windows)]
    w=w.float();u=u.float()
    if not simple:
        from train139 import approach_labels,tracking
        from train138 import action_term
        c=u.new_tensor(np.concatenate([d['contact'][int(d['begin']):] for d in samples]))
        rot=u.new_tensor(rotations(x[ix[:,-1]].cpu().numpy()))
        lab=approach_labels(c,rot,tick,phase)
        mat=u.new_tensor(base['response'])
    edge=(u[:,6]!=x[ix[:,-1],33])&(tick>0)&(phase<0)
    def batch(seq):return torch.as_tensor(np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in seq]),device='cuda')
    def forward(b):
        unique,inv=torch.unique(ix[b],return_inverse=True)
        def view(bank):return bank[unique].permute(0,3,1,2).float()/255.
        marks,local=net.frames(view(rgb),view(tile))
        return net.decide(marks[inv],local[inv],x[ix[b]],tick[b])[:2]
    def costs(b,p,jaw):
        return action_losses(p,jaw,u[b],w[b],edge[b])
    @torch.no_grad()
    def metric(group):
        b=batch(group)
        p,jaw=[torch.cat(v) for v in zip(*(forward(k) for k in b.split(128)))]
        motion,timing=costs(b,p,jaw)
        return dict(action=float(motion+timing),motion=float(motion),timing=float(timing),samples=len(b))
    groups=[net.vision.detector,net.vision.motion,net.head,net.turn,net.detail,net.robot,net.fuse,net.adjust,net.native]
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=r) for m,r in zip(groups,RATES,strict=True)],weight_decay=.01)
    epochs=1 if pilot else EPOCHS
    order=np.r_[fit,np.tile(corrected,3)]
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(order)+31)//32))
    history=[];grad={};best=None
    def evaluate(k):
        item=dict(epoch=k,validation=metric(valid),correction_fit=metric(corrected))
        history.append(item)
        print(k,item,round(time.monotonic()-start,1),flush=True)
    evaluate(0)
    if not pilot:assert abs(history[0]['validation']['action']-base['history'][base['best']]['action'])<.0001
    for k in range(1,epochs+1):
        seq=rng.permutation(order)
        for j in range(0,len(seq),32):
            b=batch(seq[j:j+32])
            p,jaw=forward(b)
            motion,timing=costs(b,p,jaw)
            loss=motion+timing
            if not simple:
                delta=p-u[b,:6]
                turn,pos,joint=tracking(delta,mat,rot[b],phase[b],tuple(v[b] for v in lab))
                loss=loss+.4*action_term(delta,mat,rot[b],c[b])+.45*turn+.25*pos+.35*joint
            opt.zero_grad(set_to_none=True)
            if not grad:
                for key,m in [('vision',net.vision.detector),('native',net.native),('robot',net.robot),('wrist',net.turn),('actions',net.adjust)]:
                    v=torch.autograd.grad(motion+timing,list(m.parameters()),retain_graph=True)
                    grad[key]=float(sum(a.square().sum() for a in v).sqrt())
                assert min(grad.values())>0 and np.isfinite(list(grad.values())).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step();sched.step()
        evaluate(k)
        if best is None or history[k]['validation']['action']<history[best]['validation']['action']:
            best=k;weights=copy.deepcopy(net.state_dict())
    net.load_state_dict(weights)
    with np.load(root/'native123/example.npz') as a:sample=tuple(torch.from_numpy(a[k]) for k in ['rgb','state','step'])
    export(net,sample,out/'catch.pt')
    assert digest(src/'catch.pt')==SOURCE
    info=dict(run=run,source=SOURCE,plan=base['plan'],seed=SEED,source_rgb=1024,cache=cache,
        weights=digest(out/'catch.pt'),train=len(fit),validation=len(valid),pilot=pilot,grad=grad,
        correction_ids=[ids[i] for i in corrected],rehearsal_ids=[ids[i] for i in fit if i not in corrected],
        validation_ids=[ids[i] for i in valid],prefix_excluded=excluded,repeats=4,history=history,best=best,
        rates=RATES,epochs=epochs,parameters=sum(p.numel() for p in net.parameters()),
        seconds=time.monotonic()-start,gpu_MB=torch.cuda.max_memory_allocated()//2**20)
    if simple:info.update(loss_terms=['motion','timing'],geometry_labels=False)
    write(out/'fit.json',info)
    print('done',best,info['weights'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]),'--pilot' in sys.argv)
