"""Prove identity, train/validation isolation and successful handoff supervision."""
from verify119 import read,sha,np
from pathlib import Path
import zipfile,json,hashlib,io

def verify_training(path):
    root=path.parent
    logs=Path('output/mt140')
    data=root/'recover140_data'
    base=read(root/'track139/fit.json')
    info=read(path/'fit.json')
    assert info['run']==path.name and path.name in ('repair140','simple141') and not info['pilot']
    if path.name=='simple141':
        ref=read(root/'repair140/fit.json')
        assert info['loss_terms']==['motion','timing'] and info['geometry_labels'] is False
        for k in ('source','seed','rates','plan','cache','prefix_excluded','repeats','parameters',
                  'correction_ids','rehearsal_ids','validation_ids','epochs'):
            assert info[k]==ref[k],k
        assert info['weights']!=ref['weights']
        assert abs(info['history'][0]['validation']['action']-ref['history'][0]['validation']['action'])<1e-5
    assert info['source']==sha(root/'track139/catch.pt')==base['weights']
    assert info['weights']==sha(path/'catch.pt')!=info['source']
    assert info['parameters']==base['parameters'] and info['source_rgb']==1024
    plan=read(root/'forecast115/plan.json')
    assert info['plan']==sha(root/'forecast115/plan.json')==base['plan']
    ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
    validation=set(plan['validation'])
    assert len(validation)==info['validation']==500 and set(info['validation_ids'])==validation
    changed=info['correction_ids'];old=info['rehearsal_ids']
    assert len(changed)==139 and len(old)==1800 and len(set(changed+old))==info['train']==1939
    assert set(changed+old)<=ids-validation
    attempts=read(logs/'attempts-500.json')
    assert len(attempts)==len(set(r['state'] for r in attempts))==len(set(r['id'] for r in attempts))==500
    assert all(r['id'] in ids-validation and r['model']==info['source'] for r in attempts)
    assert [r['id'] for r in attempts if r['accepted']]==changed
    audit=read(logs/'audit-500.json')
    assert [r['id'] for r in audit if r['ok']]==changed
    assert len({r['video'] for r in audit})==len(changed)
    assert sum(r['begin'] for r in audit)==info['prefix_excluded']
    assert all(r['replayed'] and 0<r['begin']<r['steps'] for r in audit)
    assert info['cache']==sha(data/'cache-500.zip')
    assert info['epochs']==4 and info['repeats']==4
    assert min(info['grad'].values())>0 and np.isfinite(list(info['grad'].values())).all()
    h=info['history']
    assert len(h)==5 and info['best']==min(range(1,5),key=lambda i:h[i]['validation']['action'])
    assert abs(h[0]['validation']['action']-base['history'][base['best']]['action'])<.0001
    for item in h:
        assert item['validation']['samples']==7774
        assert item['correction_fit']['samples']==sum(r['steps']+10-r['begin'] for r in audit)
        for k in ['validation','correction_fit']:assert np.isfinite(list(item[k].values())).all()
    return info
