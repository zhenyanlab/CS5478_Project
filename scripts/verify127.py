"""Verify the delivered policy, seed exclusion and real terminal-reward training ledger."""
from verify119 import sha,read
import csv,numpy as np

def verify_training(path):
    focus=path.name in ('focus129','step130')
    prior=path.parent/('branch128' if focus else 'native16')
    dataset=path.parent/'forecast115'
    info=read(path/'fit.json')
    frozen=read(prior/'fit.json')
    expected=('2df0ba28b394650dbac80edf58a2cef3cd14273b35831e735adccaf79d600814' if focus else
              'ff87162daa168b34ecd964c78d8d9b98340e08ee8c2061a053865bbe11b9ca18')
    assert info['source']==sha(prior/'catch.pt')==frozen['weights']==expected
    assert info['run']==path.name and not info['pilot']
    assert info['weights']==sha(path/'catch.pt')!=info['source']
    assert info['plan']==sha(dataset/'plan.json')==frozen['plan']
    assert all(info[k]==frozen[k] for k in ('source_rgb','width','layers','heads','parameters'))
    assert info['training_sha']==sha(path/'training.json')
    plan=read(dataset/'plan.json')
    assert sha(dataset/'index.csv')==plan['index']
    with (dataset/'index.csv').open(encoding='utf-8-sig') as f:
        source={int(r[0]):r[23] for r in list(csv.reader(f))[1:] if r[26]=='训练' and float(r[13])==80}
    assert len(source)==10000 and set(source).isdisjoint(plan['validation'])
    eligible=[109000000+k+i for k,side,_ in plan['batches'] if side=='prepared' for i in range(25)
        if 109000000+k+i in source]
    ledger=read(path/'training.json')
    if focus:
        h=sha(prior/'training.json')
        assert h==frozen['training_sha']
        pool=np.random.default_rng(712701).permutation(eligible)[1056:]
        order=np.random.default_rng(581128).permutation(pool)
        old=read(prior/'training.json')['groups']
        assert [r['id'] for r in old]==order[10:1260].tolist()
        hard=[r['id'] for r in old if 'stable' in r['kinds'] and set(r['kinds']) & {'miss','invalid'}]
        assert len(hard)==324
        rng=np.random.default_rng(829129)
        fresh=rng.permutation(sorted(order[1260:].tolist())).tolist()
        if path.name=='step130':
            assert info['selection']==dict(fresh=500,credit='single_step')
            ids=np.random.default_rng(953130).permutation(fresh[186:])[10:510]
            assert not set(ids).intersection(r['id'] for r in read(path.parent/'focus129/training.json')['groups'])
            return verify_groups(info,ledger,eligible,source,ids)
        assert info['selection']==dict(priority=324,fresh=176,ledger=h)
        ids=rng.permutation(hard+fresh[10:186])
        return verify_groups(info,ledger,eligible,source,ids)
    if path.name=='branch128':
        return verify_groups(info,ledger,eligible,source)
    assert info['algorithm']=='PPO' and info['seed']==712701
    ordered=np.random.default_rng(info['seed']).permutation(eligible)
    rows=ledger['episodes'];batches=ledger['history']
    assert len(batches)==info['batches']==32 and len(rows)==info['episodes']==1024
    assert [r['id'] for r in rows]==ordered[32:1056].tolist()
    assert len({r['state_sha'] for r in rows})==len(rows)
    assert all(r['state_sha']==source[r['id']] and r['reward'] in (0,1) and (r['active'] or not r['reward']) and r['decisions']>0 for r in rows)
    assert sum(r['reward'] for r in rows)==info['rewards']
    assert sum(r['decisions'] for r in rows)==info['decisions']
    for i,b in enumerate(batches):
        group=rows[i*32:(i+1)*32]
        assert b['batch']==i+1 and b['won']==sum(r['reward'] for r in group)
        assert b['decisions']==sum(r['decisions'] for r in group)
        assert b['updated']==(0<b['won']<32)
        if b['updated']:
            assert b['steps'] in (1,2) and np.isfinite(b['kl'])
            assert all(np.isfinite(b['grads'][k]) and b['grads'][k]>0 for k in ('vision','native','temporal','action'))
    assert any(b['updated'] for b in batches)
    return info

def verify_step(row):
    from step130 import intervention
    ref=row['reference'];j=ref['pivot']
    assert j==intervention(row['id'],ref['grip'],ref['reach'])
    assert len(bytes.fromhex(ref['pivot_state']))==32
    assert ref['kind'] in ('stable','lost','miss','invalid')
    if not j:assert row['state_sha']==ref['pivot_state']
    assert all(len(path)>j and path[:j]==ref['grip'][:j] for path in row['grip'])
    a=np.array(row['probes'])
    assert a.shape==(8,7) and np.unique(a,axis=0).shape[0]==8
    assert np.isfinite(a).all() and np.max(abs(a))<=1 and np.max(np.linalg.norm(a[:,3:6],axis=1))<.550001
    assert all(a[i,6]==(1 if path[j]=='C' else -1) for i,path in enumerate(row['grip']))
    if j:assert len(set(map(tuple,row['first'])))==1
    else:assert row['probes']==row['first']

def verify_groups(info,ledger,eligible,source,ids=None):
    single=info['run']=='step130'
    seed=953130 if single else (581128 if ids is None else 829129)
    assert info['algorithm']=='group PPO' and info['seed']==seed and info['lr_multiplier']==4
    assert info['temperature']==.95 and info['sigma']==[.08,.08,.045,.04,.04,.04]
    if ids is None:
        pool=np.random.default_rng(712701).permutation(eligible)[1056:]
        ids=np.random.default_rng(info['seed']).permutation(pool)[10:1260]
    rows=ledger['groups'];logs=ledger['history']
    assert [x['id'] for x in rows]==ids.tolist()
    assert info['releases']==len(rows)==len(set(r['state_sha'] for r in rows))==len(ids)
    assert info['branches']==8 and info['episodes']==len(ids)*8
    assert info['batches']==len(logs)==len(ids)//10
    for row in rows:
        assert row['state_sha']==source[row['id']]
        assert len(set(row['paths']))==len(row['paths'])==len(row['grip'])==len(row['kinds'])==8
        assert all(x in ('stable','invalid','miss','lost') for x in row['kinds'])
        assert row['rewards']==[int(x=='stable') for x in row['kinds']]
        if single:verify_step(row)
        a=np.array(row['first'])
        assert a.shape==(8,7) and np.isfinite(a).all() and np.max(abs(a))<=1
        assert np.max(np.linalg.norm(a[:,3:6],axis=1))<.550001
        assert all(len(s)>0 and set(s)<=set('OC') and a[i,6]==(1 if s[0]=='C' else -1)
                   for i,s in enumerate(row['grip']))
    for i,b in enumerate(logs):
        group=rows[10*i:10*(i+1)]
        assert b['batch']==i+1 and b['won']==sum(sum(x['rewards']) for x in group)
        assert b['mixed']==sum(0<sum(x['rewards'])<8 for x in group)
        if single:assert b['credited']==len(group)*8
        assert b['decisions']==sum(len(s) for x in group for s in x['grip'])
        assert b['updated']==bool(b['mixed'])
        if b['updated']:
            assert b['steps'] in (1,2) and np.isfinite(b['kl'])
            assert all(np.isfinite(b['grads'][k]) and b['grads'][k]>0 for k in ('vision','native','temporal','action'))
    assert info['mixed']==sum(b['mixed'] for b in logs)>0
    assert info['decisions']==sum(b['decisions'] for b in logs)
    assert info['rewards']==sum(b['won'] for b in logs)
    return info
