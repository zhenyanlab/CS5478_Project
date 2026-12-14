"""Heavy-only expansion. Never reads the evaluation split."""
from wide_impacts import run
from brake_intercept import solve
from moving_dataset import *
from train_moving import rebuild

def search_group(job):
    root,i,budget,count=job
    p=root/'train'/str(i)
    rows=json.loads((p/'cases.json').read_text())
    eligible=sorted((r for r in rows if r['status']=='eligible'),key=lambda r:r['rank'])
    # Offline ranking is for demonstration collection only.
    chosen=eligible[:count]
    results=[]
    for r in chosen:
        key=f"{i}_{r['id']}"
        path=root/'solutions'/(key+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            if old['success'] or old['attempt']>=budget:
                results.append(old['success']);continue
        results.append(solve((root,root/'solutions',key,10,budget))[2])
    return i,len(eligible),len(results),sum(results)

if __name__=='__main__':
    root=Path(sys.argv[1]);mode=sys.argv[2]
    if mode=='generate':
        root.mkdir();(root/'solutions').mkdir()
        cfg=dict(seed=53000,n=128,ids=[i for i in range(21,53) if i%4],test_groups=[],mass=.08)
        (root/'plan.json').write_text(json.dumps(cfg))
        jobs=[(root,i,cfg['n'],cfg['seed'],True,'heavy') for i in cfg['ids']]
        fn=run
    elif mode=='search':
        cfg=json.loads((root/'plan.json').read_text())
        jobs=[(root,i,120,6) for i in reversed(cfg['ids']) if (root/'train'/str(i)/'cases.json').exists()]
        fn=search_group
    else:raise ValueError(mode)
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        for result in pool.imap_unordered(fn,jobs):print(result,flush=True)
