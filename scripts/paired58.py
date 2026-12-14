"""Second, previously unused seed. Both resolutions run on CPU with identical physics."""
from whole58 import *
from benchmark53 import generate

def group_new(job):
    root,g,size=job;torch.set_num_threads(1)
    test=root/'fresh58';p=test/'test'/str(g)
    dest=test/('actions_'+str(size));dest.mkdir(exist_ok=True)
    if size==128:predict=load(root/'whole57/direct.pt','cpu');sensor=WholeHistory
    else:predict=load256(root/'whole58/direct.pt');sensor=WholeHistory256
    rows=[]
    for c in read(test/'frozen.json'):
        if c['group']!=g:continue
        k=c['id'];r=read(p/'cases.json')[k]
        metrics,_=rollout(st.base,p,r,predict,opening=10,record_path=dest/f'fresh_{g}_{k}.npz',sensor_cls=sensor)
        rows.append(dict(split='fresh',**c,**metrics))
    save(test/f'{size}_{g}.json',rows)
    return size,g,len(rows),sum(r['caught'] for r in rows)

def report_new(test):
    cfg=read(test/'plan.json');assert cfg['seed']==58000
    rows=[]
    for size in (128,256):
        a=sum([read(test/f'{size}_{g}.json') for g in cfg['ids']],[])
        assert [{k:r[k] for k in ('group','id','grams')} for r in a]==read(test/'frozen.json')
        verify(test,str(size),a);rows.append(a)
    result={str(g):paired(*[[r for r in a if not g or r['grams']==g] for a in rows]) for g in (0,50,80)}
    result.update(old=128,new=256,bilateral_trials=[sum(r['peak_bilateral_ms']>0 for r in a) for a in rows])
    save(test/'summary.json',result);print(result)

if __name__=='__main__':
    root=Path(sys.argv[1]);test=root/'fresh58';mode=sys.argv[2]
    if mode=='generate':generate(test,58000)
    elif mode=='report':report_new(test)
    else:
        assert mode in ('128','256')
        with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
            for row in pool.imap_unordered(group_new,[(root,g,int(mode)) for g in read(test/'plan.json')['ids']]):print(row,flush=True)
