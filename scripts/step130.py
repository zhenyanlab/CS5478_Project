"""Choose one decision per training release for a common-prefix intervention."""
from pathlib import Path
import sys
import numpy as np

SEED=953130
ORIGINAL='2df0ba28b394650dbac80edf58a2cef3cd14273b35831e735adccaf79d600814'

def choose(plan,pilot):
    from branch128 import select,selected
    pool=sorted(set(select(plan)[1056:])-set(selected(plan,False))-set(selected(plan,True)))
    # Previous targeted run and its smoke test used offsets 0..185.
    unused=np.random.default_rng(829129).permutation(pool)[186:]
    ordered=np.random.default_rng(SEED).permutation(unused).tolist()
    return ordered[:10] if pilot else ordered[10:510]

def intervention(ident,grip,reach):
    """Use the reference path only for choosing a decision available before termination."""
    assert 1<=reach<=len(grip)
    closes=[i for i in range(1,reach) if grip[i-1:i+1]=='OC']
    last=closes[-1] if closes else min(2,reach-1)
    # Include early pursuit, neighbouring closure steps, and first post-contact
    # command only if the grip is still intact when that command is due.
    rng=np.random.default_rng([SEED,ident])
    options=[0,max(0,last-1),last,min(last+1,reach-1),reach-1]
    if reach<len(grip):options.append(reach)
    return int(rng.choice(options))

if __name__=='__main__':
    from branch128 import run,read
    root=Path(sys.argv[1]);pilot='--pilot' in sys.argv
    ids=choose(read(root/'forecast115/plan.json'),pilot)
    assert len(ids)==(10 if pilot else 500)
    run(root,pilot,name='step130',parent='branch128',expected=ORIGINAL,seed=SEED,
        release_ids=ids,details=dict(fresh=len(ids),credit='single_step'),single=True)
