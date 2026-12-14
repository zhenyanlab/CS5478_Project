"""Audit the training-only expansion. Count impact identities separately from corrective branches."""
from pathlib import Path
import numpy as np,json,sys
from collections import Counter

def read(p):return json.loads(p.read_text())

def check(z,repair):
    post=z['post'];a=z['actions'];skip=int(z['skip'])
    assert len(post)>=6000 and post[-6000:,3].all() and not post[:,1].any()
    assert skip==(2 if repair else 0)
    if repair:
        fail=z['failed_post'];fa=z['failed_actions']
        assert fail[:,1].any()
        np.testing.assert_array_equal(fa[:skip],a[:skip])
        np.testing.assert_array_equal(fail[:skip*10],post[:skip*10])
        assert not np.allclose(fa[skip,:3],a[skip,:3])
    n=len(a)-skip
    assert n>0 and z['proprio'].shape==(n,8,60)
    images=z['images'];assert images.shape==(n,8,128,256,3) and images.any()
    assert np.isfinite(z['proprio']).all() and np.isfinite(a).all() and np.max(np.abs(a))<=1.00001
    np.testing.assert_array_equal(z['y'],a[skip:][:,[0,1,2,6]])
    return n

def audit(root):
    out=root/'expanded53';data=root/'heavy53';cfg=read(data/'plan.json')
    assert cfg['seed']==53000 and not cfg['test_groups']
    stats=Counter();files=[];parents=set();heavy_groups=set()
    for i in cfg['ids']:
        p=data/'train'/str(i);motion=read(p/'motion.json')
        assert motion['valid'] and motion['stable'] and motion['control']
        rows=read(p/'cases.json');assert len(rows)==cfg['n']
        stats['simulations']+=len(rows)
        stats['eligible']+=sum(r['status']=='eligible' for r in rows)
        assert all(r['spec']['ball_mass_kg']==.08 for r in rows)
        top=sorted((r for r in rows if r['status']=='eligible'),key=lambda r:r['rank'])[:6]
        for r in top:
            key=f"{i}_{r['id']}";s=read(data/'solutions'/(key+'.json'))
            assert s['success']==(data/'solutions'/(key+'.npz')).exists()
            stats['searched']+=1;stats['found']+=int(s['success'])
    original=read(root/'direct52/training.json')
    assert original['episodes']==68 and original['windows']==966
    files.extend(k+'/expert.npz' for k in original['keys'])
    seen=set()
    for r in read(out/'old.json')+read(out/'new.json'):
        assert r['key'] not in seen;seen.add(r['key'])
        source=root/r['source'];group=r['group'];k=r['id']
        assert group not in read(source/'plan.json').get('test_groups',[])
        p=source/'train'/str(group)
        with np.load(p/f'{k}.npz') as f:
            c=f['contacts'];assert c[:,2].any() and not c[:,1].any() and not c[-10:,:2].any()
            assert c[:np.argmax(c[:,2]),3].all() and np.allclose(f['pre'][:,6],1)
        if r['base']:
            assert r['source']=='heavy53' and r['grams']==80
            parents.add(r['key']);heavy_groups.add(group)
        for repair in (False,True):
            if not (r['repair'] if repair else r['base']):continue
            f=out/'samples'/(r['key']+('_repair' if repair else '')+'.npz')
            with np.load(f) as z:n=check(z,repair)
            category='repair' if repair else 'base'
            stats[category]+=1;stats[category+'_windows']+=n
            if repair and r['grams']==80:stats['heavy_repairs']+=1
            files.append(f.relative_to(root).as_posix())
    assert len(parents)==stats['found'] and len(files)==len(set(files))
    assert len(list((out/'samples').glob('*.npz')))==len(files)-68
    stats.update(dict(new_groups=len(heavy_groups),distinct_impacts=68+len(parents),
        heavy_impacts=11+len(parents),training_sequences=len(files),windows=966+stats['base_windows']+stats['repair_windows']))
    manifest=dict(stats=dict(stats),files=files)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(dict(stats))
if __name__=='__main__':audit(Path(sys.argv[1]))
