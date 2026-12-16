"""Offline check of fresh initialization, corpus identity and epoch selection."""
from pathlib import Path
from verify119 import read,sha,np
from train142 import SEED,EPOCHS,BS,RATES,fresh,fingerprint,torch

def verify_metadata(info,root,pilot=False):
    assert info['run']=='scratch142' and info['pilot'] is pilot
    assert info['source'] is None and info['initialization']=='random'
    assert info['pretraining'] is None and 'features' not in info
    assert info['seed']==SEED and info['rates']==RATES and info['batch_size']==BS
    assert info['loss_terms']==['motion','timing']
    with torch.random.fork_rng(devices=[]):
        net=fresh()
        assert info['initial_digest']==fingerprint(net)
        assert info['parameters']==sum(p.numel() for p in net.parameters())==34148066
    assert (info['layers'],info['width'],info['source_rgb'])==(16,512,1024)
    path=root/'forecast115'/('smoke-plan.json' if pilot else 'plan.json')
    assert info['plan']==sha(path)
    plan=read(path)
    assert plan['pilot'] is pilot
    ids={109000000+k+i for k,_,_ in plan['batches'] for i in range(25)}
    held=set(read(root/'forecast115/plan.json')['validation'])
    val=set(plan['validation'])|(held&ids)
    assert len(ids)==25*len(plan['batches']) and val<=ids
    assert len(ids-val)==info['train'] and len(val)==info['validation']
    assert info['cached_frames']==info['train_windows']+info['validation_windows']+len(ids)*7
    assert info['epochs']==(1 if pilot else EPOCHS)
    if not pilot:
        assert (info['train'],info['validation'],info['train_windows'],info['validation_windows'])==(10000,500,156916,7774)
        assert info['cache_digest']=='9f047ff0bf5f688a468a886952de43c964eabd60b3b24d3d3cba317415404759'
    assert set(info['grad'])=={'vision','motion','head','turn','detail','robot','fusion','adjust','native'}
    assert all(np.isfinite(x) and x>0 for x in info['grad'].values())
    history=info['history']
    assert [r['epoch'] for r in history]==list(range(info['epochs']+1))
    assert info['best']==min(range(1,len(history)),key=lambda i:history[i]['action'])
    assert info['black']['epoch']==info['best']
    for r in [*history,info['black']]:
        assert np.isfinite(list(r.values())).all() and np.isclose(r['action'],r['motion']+r['timing'])
        assert min(r['motion'],r['timing'])>=0 and 0<=r['chase_jaw']<=1
    return info

def verify_training(path):
    assert path.name=='scratch142'
    info=verify_metadata(read(path/'fit.json'),path.parent)
    pilot=verify_metadata(read(Path('output/mt142/pilot.json')),path.parent,True)
    assert info['weights']==sha(path/'catch.pt')!=pilot['weights']
    assert info['initial_digest']==pilot['initial_digest']
    assert list(path.glob('*.pt'))==[path/'catch.pt']
    return info
