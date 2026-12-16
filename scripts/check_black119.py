"""Compare independent, unpaired V119 cohorts and verify the RGB boundary logs."""
from collections import Counter
import csv, sys
from pathlib import Path
from metrics117 import wilson, difference
from verify119 import read, rows, sha, SHA, np
from pack_position_data import write


def classify(m):
    return 'stable' if m['stable'] else 'lost' if m['active'] else 'invalid' if m['caught'] else 'miss'


def check_gate(z):
    a=z['model_actions']
    if 'model_extra' in z:a=np.vstack((a,z['model_extra']))
    log=z['rgb_audit']
    state=z['robot_history']
    assert len(a)>0 and log.shape==(len(a),3) and state.shape==(len(a),8,54)
    assert np.isfinite(state).all() and np.isfinite(a).all()
    assert (log[:,1]>0).all() and (log[:,2]==0).all()
    np.testing.assert_array_equal(log[:,0],np.arange(len(a)))
    np.testing.assert_array_equal(state[1:,:-1],state[:-1,1:])
    np.testing.assert_allclose(state[1:,-1,27:34],a[:-1],rtol=0,atol=1e-6)
    np.testing.assert_allclose(z['model_times'],np.arange(len(a))*.02,rtol=0,atol=1e-8)
    return len(a)


def collect(folder,states,seeds,black):
    d=read(folder/'results.json')
    replay=read(folder/'audit/replay.json')
    assert replay['source']==sha(folder/'results.json') and d['model']==SHA
    assert len(d['rows'])==512 and len({tuple(v['hit']['joints']) for v in d['rows']})==512
    eligible=[r for r in d['rows'] if r['eligible']]
    assert [r['index'] for r in replay['rows']]==[r['index'] for r in eligible]
    assert all(r['expert']['stable_contact'] for r in replay['rows'])
    assert [r['category'] for r in replay['rows']]==[classify(r['model']) for r in eligible]
    n=len(eligible);stats=Counter(classify(r['model']) for r in eligible)
    w=stats['stable'];extra=sum(r['model']['stable'] for r in d['rows'] if not r['eligible'])
    active=w+stats['lost']
    assert len(rows(folder/'independent.csv'))==1*501*extra
    assert d['summary']==dict(n=512,eligible=n,won=w,failed=n-w,unscored=512-n,rate=w/n,other_success=extra)
    first=[];expert=[];agree=0;calls=0;table=[];wins=[]
    for i,r in enumerate(d['rows']):
        assert i==r['index'] and r['seed'] not in seeds and r['state_sha'] not in states
        states.add(r['state_sha']);seeds.add(r['seed'])
        assert r['strike']['ball_mass_kg']==.08 and r['hit']['tick']<r['release']
        m=r['model']
        with np.load(folder/'eval'/d['run']/f'{i}.npz',allow_pickle=False) as z:
            assert z['contacts'][r['hit']['tick']-1,2]>0
            assert (z['pre'][:,6]>.999).all() and (z['approach'][:,6]>.999).all()
            u=z['model_actions']
            first.append(u[0])
            if black:
                calls+=check_gate(z)
                assert len(z['rgb_audit'])==len(u)+m['extra']
            if r['eligible']:
                c=z['expert_hold']
                assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
                expert.append(z['expert_actions'][0])
                agree+=int(np.sign(first[-1][1])==np.sign(expert[-1][1]))
            if m['caught']:
                c=z['model_hold']
                assert c.shape==(501,4) and m['extra']==10
                assert m['stable']==bool(m['active'] and c[:,3].all() and not c[:,1].any())
                if m['active']:
                    assert m['free_ms']>=20 and m['gap_mm']>=1 and (u[:,6]<0).any() and u[-1,6]>0
            else:assert not m['active'] and not m['stable']
            if m['stable']:wins.append(i)
            if black:table.append([i,int(r['eligible']),int(m['active']),int(m['stable']),classify(m),len(z['rgb_audit']),
                int(z['rgb_audit'][:,2].max()),*u[0,:3],m.get('free_ms'),m.get('gap_mm'),m['ms'],m.get('first_loss_ms')])
    result=dict(d['summary'],active=active,counts=stats,hold=w/active if active else None,ci=wilson(w,n),
                initial_negative=np.sum(np.asarray(first)[:,:3]<0,axis=0).tolist(),expert_negative_y=int((np.asarray(expert)[:,1]<0).sum()),
                sign_agree_y=agree,stable_ids=wins,eval_sha=sha(folder/'results.json'))
    if black:
        result.update(forwards=calls,zero_frames=calls*8)
    return result,table


def run(folder):
    src=folder.parent;protocol=read(folder/'protocol.json')
    assert sha(src/'catch.pt')==protocol['weights']==SHA
    assert protocol['reference']==sha(src/'results.json') and protocol['count']==512
    assert protocol['evaluator']==sha(Path(__file__).with_name('eval_black119.py'))
    skip=read(src/'exclusion.json')
    states=set(skip['states']);seeds=set(skip['seeds'])
    base,_=collect(src,states,seeds,False)
    black,table=collect(folder,states,seeds,True)
    diff=difference(black['won'],black['eligible'],base['won'],base['eligible'])
    report=dict(normal=base,black=black,black_minus_normal_pp=diff)
    with (folder/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows([['试验编号','专家可稳接','主动夹回','稳住一秒','模型结果','推理次数','模型输入像素最大值',
            '首步X','首步Y','首步Z','完全脱离_ms','最大间隙_mm','夹回或终止_ms','首次失稳_ms'],*table])
    write(folder/'comparison.json',report)
    print(report)
    return report


if __name__=='__main__':run(Path(sys.argv[1]))
