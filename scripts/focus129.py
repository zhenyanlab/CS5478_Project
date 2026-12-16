"""Same PPO objective. Resample training releases with both recoveries and missed opportunities."""
from pathlib import Path
import sys
from branch128 import run,read,select,selected,np,digest

ORIGINAL='2df0ba28b394650dbac80edf58a2cef3cd14273b35831e735adccaf79d600814'
SEED=829129

def choose(plan,previous,pilot):
    ordered=selected(plan,False)
    assert [r['id'] for r in previous]==ordered
    hard=[r['id'] for r in previous if 'stable' in r['kinds'] and
          ('miss' in r['kinds'] or 'invalid' in r['kinds'])]
    unused=set(select(plan)[1056:])-set(ordered)-set(selected(plan,True))
    rng=np.random.default_rng(SEED)
    other=rng.permutation(sorted(unused)).tolist()
    assert 0<len(hard)<500 and len(other)>=510
    if pilot:return other[:10],0
    ids=rng.permutation(hard+other[10:510-len(hard)]).tolist()
    assert len(ids)==len(set(ids))==500 and set(ids).isdisjoint(plan['validation'])
    return ids,len(hard)

if __name__=='__main__':
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    source=root/'branch128/training.json'
    h=digest(source)
    assert h==read(root/'branch128/fit.json')['training_sha']
    ids,n=choose(read(root/'forecast115/plan.json'),read(source)['groups'],pilot)
    print('priority',n,'fresh',len(ids)-n,flush=True)
    run(root,pilot,name='focus129',parent='branch128',expected=ORIGINAL,seed=SEED,
        release_ids=ids,details=dict(priority=n,fresh=len(ids)-n,ledger=h))
