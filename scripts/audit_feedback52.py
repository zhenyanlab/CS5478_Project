"""Verify test isolation, per-step decisions, paired results and newly replayed training data."""
from feedback52 import *

def summarize(rows):
    by_mode={}
    for mode in ('old','fixed','feedback','black'):
        sub=[r for r in rows if r['mode']==mode]
        assert sub and len(sub)==len({(r['group'],r['id']) for r in sub})
        for r in sub:
            assert len(r['latency_ms'])==(len(r['choices']) if mode in ('feedback','black') else 1)
            assert not r['caught'] or (not r['ground'] and r['peak_ms']>=12000)
        times=np.concatenate([r['latency_ms'] for r in sub])
        by_mode[mode]=dict(total=len(sub),caught=sum(r['caught'] for r in sub),
            light=sum(r['caught'] for r in sub if r['grams']==50),heavy=sum(r['caught'] for r in sub if r['grams']==80),
            switched=sum(len(set(r['choices']))>1 for r in sub),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
    return by_mode

def audit(root):
    data=root/'fresh52';out=root/'feedback52'
    cfg=read(data/'plan.json');rows=read(out/'evaluation.json')
    assert not {p.name for p in (data/'train').iterdir()} & {p.name for p in (data/'test').iterdir()}
    meta=read(out/'training.json')
    assert len(set(meta['keys']))==58 and all(k.startswith(SOURCES) for k in meta['keys'])
    expected={(p.name,r['id']) for p,r in jobs(data)}
    for mode in ('old','fixed','feedback','black'):
        assert {(r['group'],r['id']) for r in rows if r['mode']==mode}==expected
    for r in rows:
        if r['mode']!='feedback':continue
        with np.load(out/f"{r['group']}_{r['id']}.npz") as f:
            a=f['post'];assert len(f['actions'])==len(r['choices'])
            assert bool(a[:,1].any())==r['ground']
            assert int(longest(a[:,3]))*2==r['peak_ms']
    demos=read(data/'solutions/replay.summary.json')
    for key,r in demos:
        assert r['group'] not in cfg['test_groups'] and r['hold_ms']>=12000 and not r['ground']
        with np.load(data/'solutions/examples'/key/'expert.npz') as f:assert len(f['y'])==r['examples']
    diag=read(data/'test_diagnostics/results.json')
    assert {key for key,*_ in diag}=={g+'_'+str(k) for g,k in expected}
    diagnostic=sum(bool(r[2]) for r in diag)
    allrows=[r for split in ('train','test') for p in (data/split).iterdir() for r in read(p/'cases.json')]
    assert len(allrows)==cfg['n']*len(cfg['ids'])
    result=dict(simulations=len(allrows),eligible=sum(r['status']=='eligible' for r in allrows),
        test_light=sum(r['grams']==50 and r['mode']=='feedback' for r in rows),test_total=len(expected),
        models=summarize(rows),test_search_success=diagnostic,new_demos=len(demos),
        heavy_demos=sum('ball_mass_kg' in read(data/'train'/str(r['group'])/'cases.json')[r['id']]['spec'] for _,r in demos),
        new_windows=sum(r['examples'] for _,r in demos))
    direct=root/'direct52'
    if (direct/'evaluation.json').exists():
        training=read(direct/'training.json')
        assert set(training['keys'])==set(meta['keys'])|{'fresh52/solutions/examples/'+k for k,_ in demos}
        assert training['windows']==meta['windows']+result['new_windows']
        scores=read(direct/'evaluation.json')
        assert len(scores)==len(expected) and {(r['group'],r['id']) for r in scores}==expected
        assert all(not r['caught'] or (not r['ground'] and r['peak_bilateral_ms']>=12000) for r in scores)
        result['direct_exploratory']=dict(total=len(scores),caught=sum(r['caught'] for r in scores),
            heavy=sum(r['caught'] and r['grams']==80 for r in scores),windows=training['windows'],episodes=training['episodes'])
    save(out/'audit.json',result);print(result)
if __name__=='__main__':audit(Path(sys.argv[1]))
