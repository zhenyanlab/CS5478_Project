from audit_expand53 import read,Path,json,np,sys

def key(r):
    return int(r['group']),r['id'],r['grams']

def verify(out,name,rows):
    for r in rows:
        path=out/('actions_'+name)/f"{r['split']}_{r['group']}_{r['id']}.npz"
        with np.load(path) as z:
            post=z['post']
            assert z['opening']==10 and np.isfinite(z['actions']).all()
            ground=bool(post[:,1].any())
            held=len(post)>=6000 and bool(post[-6000:,3].all())
            assert ground==r['ground'] and (held and not ground)==r['caught']

def paired(a,b):
    x,y=[{key(r):r['caught'] for r in rows} for rows in (a,b)]
    assert len(x)==len(a)==len(b) and x.keys()==y.keys()
    return dict(n=len(x),old=sum(x.values()),new=sum(y.values()),
                gained=sum(y[k] and not x[k] for k in x),lost=sum(x[k] and not y[k] for k in x))

def report(root):
    out=root/'expanded53'
    old,new=[read(out/(n+'_eval.json')) for n in ('old','new')]
    verify(out,'old',old);verify(out,'new',new)
    assert list(map(key,old))==list(map(key,read(root/'independent54/frozen.json')))
    train=read(out/'training.json');manifest=read(out/'manifest.json')
    assert train['keys']==manifest['files'] and train['windows']==manifest['stats']['windows']
    assert len(train['curve'])==55 and np.isfinite(train['curve']).all()
    result=dict(training=manifest['stats'])
    for split,a in [('independent',old),('previous',read(root/'direct52/evaluation.json'))]:
        b=[r for r in new if r['split']==split]
        result[split]={'all':paired(a,b)}
        for g in (50,80):
            result[split][str(g)]=paired(*[[r for r in rows if r['grams']==g] for rows in (a,b)])
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':report(Path(sys.argv[1]))
