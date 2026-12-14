"""Rank different training trajectories separately before offline expert search."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np

def rank(root):
    cfg=json.loads((root/'plan.json').read_text())
    ranked=[];counts={}
    for i in range(cfg['groups']):
        if not i%4:continue
        p=root/'train'/str(i)
        rows=json.loads((p/'cases.json').read_text())
        assert len(rows)==cfg['n'] and [r['id'] for r in rows]==list(range(len(rows)))
        counts[i]=Counter(r['status'] for r in rows)
        for band in ('wide','near'):
            candidates=sorted((r for r in rows if r['status']=='failed' and r['band']==band),key=lambda r:r['rank'])
            for j,r in enumerate(candidates[:4]):
                ranked.append(dict(group=str(i),id=r['id'],band=band,score=r['rank'],priority=r['rank']+.022*j+.04*(i==9)))
    ranked.sort(key=lambda r:r['priority'])
    (root/'rank.json').write_text(json.dumps(ranked,indent=2))
    print(counts);print(ranked[:15])

def audit(root):
    cfg=json.loads((root/'plan.json').read_text());stats={};wins=[];seen=set()
    searched={f.stem:json.loads(f.read_text()) for f in (root/'search').glob('*.json')}
    refined={f.stem:json.loads(f.read_text()) for f in (root/'refine').glob('*.json')}
    assert set(refined)<=set(searched)
    for i in range(cfg['groups']):
        if not i%4:continue
        p=root/'train'/str(i);rows=json.loads((p/'cases.json').read_text())
        assert len(rows)==cfg['n']
        for r in rows:
            key=f"{i}_{r['id']}";band=r['band'];status=r['status']
            stats.setdefault(band,Counter())[status]+=1
            if status not in ('caught','failed'):continue
            with np.load(p/f"{r['id']}.npz") as f:
                c=f['contacts'];pre=f['pre']
                assert c[:,2].any() and not c[:,1].any() and c[:np.argmax(c[:,2]),3].all()
                assert not c[-10:,:2].any() and np.allclose(pre[:,6],1)
            if key in searched:
                seen.add(key);assert status=='failed'
            method='transfer' if status=='caught' else 'search'
            if refined.get(key,{}).get('success'):method='refine'
            elif status!='caught' and not searched.get(key,{}).get('success'):continue
            with np.load(root/method/(key+'.npz')) as f:
                post=f['post']
                assert len(post)>=6000 and not post[:,1].any() and post[-6000:,3].all()
            wins.append(dict(key=key,method=method,band=band,spec=r['spec']))
    assert seen==set(searched)
    report=dict(stats=stats,searched=len(searched),refined=len(refined),wins=wins)
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print(stats,len(searched),[(w['key'],w['method']) for w in wins])
if __name__=='__main__':
    {'rank':rank,'audit':audit}[sys.argv[2]](Path(sys.argv[1]))
