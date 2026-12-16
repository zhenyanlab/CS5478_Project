"""One independent random evaluation per candidate. All timing runs are unscored."""
from pathlib import Path
import subprocess,sys,json,ast,csv,time,hashlib,shutil
from verify119 import sha,read,SHA,np
from collections import Counter

N=256
def verify_model(path):
    info=read(path/'fit.json')
    if path.name in ('reinforce127','branch128','focus129','step130'):
        from verify127 import verify_training
        return verify_training(path)
    assert info['weights']==sha(path/'catch.pt')
    if path.name=='scratch142':
        from verify142 import verify_training
        return verify_training(path)
    if path.name in ('repair140','simple141'):
        from verify140 import verify_training
        return verify_training(path)
    if path.name in ('scratch137','joint138','track139'):
        from train137 import EPOCHS,RATES
        assert info['source'] is None and info['initialization']=='random' and not info['pilot']
        assert 'features' not in info and info['rates']==RATES and info['batch_size']==32
        pilot=read(Path('output')/('mt'+path.name[-3:])/'pilot.json')
        assert info['initial_digest']==pilot['initial_digest']
        assert info['weights']!=info['initial_digest']
        if path.name in ('joint138','track139'):
            assert info['aux_outputs']==(43 if path.name=='track139' else 41) and info['contact_steps']==3
            if path.name=='track139':
                assert info['tracking_steps']==5 and info['tracking_weights']==[.25,.45,.25,.35]
                n,early,late=info['tracking_counts']
                assert n==early+late and late==21000 and 31378<n<=52500
                assert all(r[k]>=0 for r in info['history'] for k in
                           ('direction_target','early_turn','track_position','track_joint'))
            assert info['contact_count']==31378 and info['contact_loss']==dict(aux=.5,action=.4,jaw=.15)
            assert info['contact_sha']=='3a0ecc9c65eb78401f20140e8e5cdae1843f295d7289dd8acacfdf67ad0ee47b'
            assert info['initial_digest']==read(Path('output/mt137/pilot.json'))['initial_digest']
            cal=info['calibration']
            assert (cal['samples'],cal['validation'])==(56916,2774)
            assert all(0<x<y for x,y in zip(cal['rmse'],cal['no_command'],strict=True))
            assert all(r[k]>=0 for r in info['history'] for k in
                       ('time_mae_ms','radial_mae_mm','speed_mae_mps','skew_mae','proxy_mm'))
        else:assert info['aux_outputs']==33
        assert info['lead_labels']==[sha(path.parent/'labels134'/f'{s}.npz') for s in ('local','prepared')]
        assert info['archives']==[sha(path.parent/'audit131'/(side+'.zip')) for side in ('local','prepared')]
        # Read only the previous run's data checksums and experiment settings for parity.
        ref=read(path.parent/'choice135/fit.json')
        for key in ('plan','layers','width','heads','cache_digest','cached_frames','source_rgb','parameters',
                    'target_digest','choice_digest','decisive','counts','motion_loss','lead_source'):
            assert info[key]==ref[key],key
        assert info['open_weight']==.65*5240/18953 and info['decision_weight']==.65
        assert info['velocity_counts']==[28764,1410] and info['velocity_extra']==.35
        assert info['rgb8_bytes']==info['cached_frames']*3*64*64
        p=info['pretraining']
        assert (p['steps'],p['count'],p['validation'],p['normalization_windows'])==([1800,2500],56916,2774,156916)
        assert len(info['history'])==EPOCHS+1 and all(np.isfinite(list(v.values())).all() for v in info['history'])
        assert {'vision','native','aux_head','aux_vision','aux_fusion'}<=info['grad'].keys()
    elif path.name in ('multi132','sequence133','lead134','choice135'):
        original=path.parent/'branch128/catch.pt'
        assert info['source']==sha(original)=='2df0ba28b394650dbac80edf58a2cef3cd14273b35831e735adccaf79d600814'
        assert info['source']!=info['weights'] and not info['pilot']
        ref=read(path.parent/'native16/fit.json')
        for key in ('plan','seed','layers','width','heads','cache_digest','cached_frames','source_rgb','parameters'):
            assert info[key]==ref[key]
        assert info['counts']==[[56916,46916,36916,27031],[2774,2274,1774,1281]]
        assert info['aux_outputs']=={'lead134':30,'choice135':33}.get(path.name,27)
        assert info['weights_loss']==[1,1,1,1,.5,.5,.5]
        assert {'vision','native','aux_head','aux_vision','aux_fusion'}<=info['grad'].keys()
        assert info['archives']==[sha(path.parent/'audit131'/(side+'.zip')) for side in ('local','prepared')]
        assert info['features']==sha(path.parent/'audit131/features.npz')
        assert len(info['history'])==5 and all(np.isfinite(list(v.values())).all() for v in info['history'])
        if path.name in ('sequence133','lead134','choice135'):
            base=read(path.parent/'multi132/fit.json')
            for key in ('source','plan','seed','target_digest','counts','rates','cache_digest','weights_loss','features','archives','parameters'):
                assert info[key]==base[key],key
            assert info['weights']!=base['weights']
            assert info['motion_loss']==dict(kind='vector_pseudo_huber',beta=.2,axis_scale=[1.,.55],
                point=.65,window=.35,steps=3,phase=[-3,1],normalizer='sqrt_length')
            assert all(r['sequence_motion']>0 for r in info['history'])
        if path.name in ('lead134','choice135'):
            base=read(path.parent/'sequence133/fit.json')
            assert info['motion_loss']==base['motion_loss'] and info['weights']!=base['weights']
            assert info['lead_ms']==[20,40,60] and info['lead_weight']==.5
            assert info['lead_labels']==[sha(path.parent/'labels134'/f'{s}.npz') for s in ('local','prepared')]
            source=Path(__file__).with_name('label134.py').read_bytes().replace(b'\r\n',b'\n')
            assert info['lead_source']==hashlib.sha256(source).hexdigest()
            assert all(0<r['lead_bce'] and all(0<=r[f'brier{h}']<=1 for h in info['lead_ms']) for r in info['history'])
        if path.name=='choice135':
            reference=read(path.parent/'lead134/fit.json')
            for key in ('lead_labels','lead_source','positive','prior','lead_ms','lead_weight','motion_loss'):
                assert info[key]==reference[key]
            assert info['weights']!=reference['weights']
            assert info['decision_weight']==.65 and info['choice_weight']==.25
            assert info['choice_counts']==[[46774,31409,15507],[2267,1521,753]]
            assert info['decisive']==[[18953,5240],[885,255]]
            assert info['choice_digest']=='a0e10c15e7c368ee941a3d1c7bc38a0cb70a75b9f7f451e53eb9ddd3a1686a84'
            assert all(row['choice_bce']>0 for row in info['history'])
    else:assert info['source']==SHA
    assert info['run']==path.name and (info['train'],info['validation'],info['train_windows'],info['validation_windows'])==(10000,500,156916,7774)
    epochs=EPOCHS if path.name in ('scratch137','joint138','track139') else 4
    assert info['epochs']==epochs and info['best']==min(range(1,epochs+1),key=lambda k:info['history'][k]['action'])
    assert min(info['grad'].values())>0
    if path.name in ('pos124','speed125','angle126'):
        ref=read(path.parent/'native16/fit.json')
        for key in ('plan','seed','source','layers','width','heads','cache_digest','cached_frames','source_rgb','parameters'):
            assert info[key]==ref[key],key
        assert info['focus']==31378 and info['calibration']['validation']==2774
        assert info['contact_weights']=={'pos124':[1,0,0],'speed125':[1,.5,0],'angle126':[1,.5,.5]}[path.name]
    return info

def evaluate(path):
    info=verify_model(path)
    if (path/'eval').exists():raise FileExistsError('Do not repeat a scored draw')
    pt=path/'catch.pt'
    native=info.get('source_rgb')==1024
    file='predict123.py' if native else 'predict114.py'
    sample=path.parent/('native123/example.npz' if native else 'temporal119/example.npz')
    cmd=[sys.executable,'-I',str(Path(__file__).with_name(file)),str(pt),str(sample)]
    a=np.array(ast.literal_eval(subprocess.check_output(cmd).decode()))
    assert a.shape==(7,) and np.isfinite(a).all() and abs(a[6])==1 and np.abs(a).max()<=1
    print('independent action',info['weights'],a,flush=True)
    if native:import eval123 as runner
    else:import eval114 as runner
    runner.e.f.main(path/'eval',pt,N,worker=runner.case,setup=runner.setup,workers=8 if native else 10)
    results,=(path/'eval').glob('*/results.json')
    shutil.copyfile(results,path/'results.json')
    verify(path)

def verify(path):
    info=verify_model(path)
    from metrics117 import wilson,write
    from fresh108 import summarize
    d=read(path/'results.json')
    assert d['model']==info['weights'] and len(d['rows'])==N and d['summary']==summarize(d['rows'])
    stable=path.parent/'temporal119';old=read(stable/'exclusion.json')
    seeds=set(old['seeds']);seen=set(old['states'])
    with (path.parent/'forecast115/index.csv').open(encoding='utf-8-sig') as f:
        seen.update(r[23] for r in list(csv.reader(f))[1:])
    previous=[stable,stable/'black-screen']+[path.parent/s for s in ['control120','depth120','wide121','vision122','native16','pos124','speed125','angle126','reinforce127','branch128','focus129','step130','multi132','sequence133','lead134','choice135']]
    previous.extend(path.parent/name for name in ('scratch137','joint138','track139','repair140','simple141','scratch142'))
    for folder in previous:
        if path.resolve()!=folder.resolve() and (folder/'results.json').is_file():
            for r in read(folder/'results.json')['rows']:
                seeds.add(r['seed']);seen.add(r['state_sha'])
    kinds=Counter();angles=set()
    for i,r in enumerate(d['rows']):
        assert r['index']==i and r['seed'] not in seeds and r['state_sha'] not in seen
        seeds.add(r['seed']);seen.add(r['state_sha']);angles.add(tuple(r['hit']['joints']))
        assert r['strike']['ball_mass_kg']==.08 and r['hit']['tick']<r['release']
        with np.load(path/'eval'/d['run']/f'{i}.npz') as z:
            m=r['model'];a=z['model_actions']
            assert a.shape[1]==7 and np.isfinite(a).all() and np.abs(a).max()<=1
            np.testing.assert_allclose(z['model_times'],.02*np.arange(len(a)+m['extra']),atol=1e-8,rtol=0)
            assert z['contacts'][r['hit']['tick']-1,2]>0 and (z['pre'][:,6]>.999).all() and (z['approach'][:,6]>.999).all()
            assert ('expert_hold' in z)==r['eligible']
            if r['eligible']:
                c=z['expert_hold']
                assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
                kinds['stable' if m['stable'] else 'lost' if m['active'] else 'invalid' if m['caught'] else 'miss']+=1
            if m['caught']:
                c=z['model_hold']
                assert m['extra']==10 and c.shape==(501,4)
                assert m['stable']==bool(m['active'] and c[:,3].all() and not c[:,1].any())
                if m['active']:assert m['free_ms']>=20 and m['gap_mm']>=1 and (a[:,6]<0).any() and a[-1,6]>0
            else:assert not m['stable'] and not m['active']
    assert len(angles)==N
    q=d['summary']
    assert sum(kinds.values())==q['eligible'] and kinds['stable']==q['won']
    report=dict(**q,ci=wilson(q['won'],q['eligible']),active=kinds['stable']+kinds['lost'],counts=kinds,source=sha(path/'results.json'))
    write(path/'checked.json',report);print(report,flush=True)

if __name__=='__main__':
    (verify if '--verify' in sys.argv else evaluate)(Path(sys.argv[1]))
