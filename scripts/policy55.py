"""Audit exact model prefixes, fine-tune conservatively, compare frozen trials."""
from direct52 import *
from report53 import paired,verify
from audit_expand53 import check

def check_fix(z,original,n):
    assert n in (1,2) and int(z['skip'])==n
    a=z['actions'];p=z['post']
    for k in ('actions','post'):np.testing.assert_array_equal(z['failed_'+k],original[k])
    assert original['post'][:,1].any() and not p[:,1].any() and len(p)>=6000 and p[-6000:,3].all()
    np.testing.assert_array_equal(a[:n],original['actions'][:n])
    np.testing.assert_array_equal(p[:10*n],original['post'][:10*n])
    assert not np.allclose(a[n],original['actions'][n])
    np.testing.assert_array_equal(z['y'],a[n:][:,[0,1,2,6]])
    m=len(a)-n
    assert z['images'].shape==(m,8,128,256,3) and z['images'].any()
    assert z['proprio'].shape==(m,8,60) and np.isfinite(z['proprio']).all()
    assert np.isfinite(a).all() and np.abs(a).max()<=1.00001

def audit(root):
    out=root/'policy55';rows=[];added=[];windows=0
    for src in ('heavy53','policy55'):
        cfg=read(root/src/'plan.json')
        for f in sorted((root/src/'solutions').glob('*.npz')):
            g,k=map(int,f.stem.split('_'));assert g in cfg['ids'] and g not in cfg['test_groups']
            key=src+'_'+f.stem;r=read(out/'records'/(key+'.json'));assert r['key']==key
            rows.append(r)
            for kind in (['base'] if src=='policy55' else [])+(['fix'] if r['skip'] else []):
                path=out/'samples'/(key+'_'+kind+'.npz')
                with np.load(path) as z,np.load(out/'original'/(key+'.npz')) as orig:
                    if kind=='fix':
                        assert r['ground'] and not r['caught']
                        check_fix(z,orig,r['skip'])
                    else:check(z,False)
                    windows+=len(z['y'])
                added.append(path.relative_to(root).as_posix())
    assert len(added)==len(list((out/'samples').glob('*.npz')))
    stats=dict(trials=len(rows),old_caught=sum(r['caught'] for r in rows),landed=sum(r['ground'] for r in rows),
               fixed20=sum(r['skip']==1 for r in rows),fixed40=sum(r['skip']==2 for r in rows),
               heavy_fixed=sum(r['grams']==80 and bool(r['skip']) for r in rows),
               fresh_base=sum(r['key'].startswith('policy55_') for r in rows),added_windows=windows)
    assert stats['fixed20']+stats['fixed40']>0
    print(stats,flush=True);save(out/'collection.json',stats)
    return read(root/'expanded53/manifest.json')['files']+added

def train(root):
    out=root/'policy55';keys=audit(root)
    assert read(out/'frozen.json') and not (out/'direct.pt').exists()
    torch.manual_seed(55);parts=[]
    for name in keys:
        with np.load(root/name) as z:parts.append(tuple(z[k] for k in ('images','proprio','y')))
    x,h,y=[torch.as_tensor(np.concatenate(v),device='cuda') for v in zip(*parts)]
    saved=torch.load(root/'direct52/direct.pt',map_location='cpu',weights_only=True)
    model=CylinderFusionPolicy();model.load_state_dict(saved['model']);model.cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5);curve=[]
    for epoch in range(8):
        losses=[]
        for idx in torch.randperm(len(y),device='cuda').split(32):
            opt.zero_grad();a=model(x[idx],h[idx])
            loss=F.smooth_l1_loss(a[:,:3],y[idx,:3],beta=.1)+.2*F.binary_cross_entropy_with_logits(a[:,3],(y[idx,3]>0).float())
            assert torch.isfinite(loss)
            loss.backward();opt.step();losses.append(loss.item())
        curve.append(float(np.mean(losses)));print(epoch,curve[-1],flush=True)
    saved['model']=model.state_dict();torch.save(saved,out/'direct.pt')
    save(out/'training.json',dict(keys=keys,windows=len(y),curve=curve,initial='direct52',lr=1e-5))

def evaluate(root,name):
    out=root/'policy55';pred=load_direct(root/name/'direct.pt')
    st.base=st.make_cylinder_sim()[0];rows=[]
    folder=out/('actions_'+name);folder.mkdir(exist_ok=True)
    for c in read(out/'frozen.json'):
        p=out/'test'/str(c['group']);r=read(p/'cases.json')[c['id']]
        assert r['status']=='eligible' and round(1000*r['spec'].get('ball_mass_kg',.05))==c['grams']
        dest=folder/f"fresh_{p.name}_{r['id']}.npz"
        metrics,_=rollout(st.base,p,r,pred,opening=10,record_path=dest)
        rows.append(dict(split='fresh',**c,**metrics));save(out/(name+'.partial.json'),rows)
    verify(out,name,rows);save(out/(name+'.json'),rows)

def report(root):
    out=root/'policy55';frozen=read(out/'frozen.json');rows={}
    cfg=read(out/'plan.json');expected=[]
    assert cfg['seed']==55000 and set(cfg['ids']).isdisjoint(cfg['test_groups'])
    for g in cfg['test_groups']:
        p=out/'test'/str(g)
        assert read(p/'motion.json')['valid']
        cases=read(p/'cases.json')
        for mass in (50,80):
            eligible=[r for r in cases if r['status']=='eligible' and round(1000*r['spec'].get('ball_mass_kg',.05))==mass]
            expected.extend(dict(group=g,id=r['id'],grams=mass) for r in eligible[:5])
    assert expected==frozen and len(frozen)==60
    trainlog=read(out/'training.json')
    assert audit(root)==trainlog['keys'] and len(set(trainlog['keys']))==len(trainlog['keys'])
    assert len(trainlog['curve'])==8 and np.isfinite(trainlog['curve']).all()
    assert trainlog['windows']==read(root/'expanded53/manifest.json')['stats']['windows']+read(out/'collection.json')['added_windows']
    for name in ('direct52','expanded53','policy55'):
        rows[name]=read(out/(name+'.json'));verify(out,name,rows[name])
        assert [{k:r[k] for k in c} for c,r in zip(frozen,rows[name])]==frozen and len(rows[name])==len(frozen)
    result=dict(collection=read(out/'collection.json'),windows=read(out/'training.json')['windows'])
    for name in ('direct52','expanded53'):
        result[name+'_vs_policy55']={str(g):paired(*[[r for r in rows[m] if not g or r['grams']==g] for m in (name,'policy55')]) for g in (0,50,80)}
    save(out/'summary.json',result);print(result)
if __name__=='__main__':
    torch.set_num_threads(1);root=Path(sys.argv[1]);mode=sys.argv[2]
    if mode=='train':train(root)
    elif mode=='report':report(root)
    else:evaluate(root,mode)
