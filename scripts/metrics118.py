"""Performance on unseen draws; historical runs appear only as aggregated baselines."""
import sys,csv,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from pack_position_data import read,write,digest
from metrics117 import difference

def describe(paths):
    t=[];records=[];seeds=set();states=set();models=set()
    for root in paths:
        d=read(root/'results.json');a=read(root/'audit/replay.json')
        assert digest(root/'results.json')==a['source'] and digest(root/'catch.pt')==d['model']
        models.add(d['model'])
        assert [v['index'] for v in a['rows']]==[v['index'] for v in d['rows'] if v['eligible']]
        for r in d['rows']:
            assert r['seed'] not in seeds and r['state_sha'] not in states
            seeds.add(r['seed']);states.add(r['state_sha']);t.append(r)
        records.extend(a['rows'])
    assert len(models)==1
    active=[r for r in records if r['category'] in ['lost','stable']]
    wins=sum(r['category']=='stable' for r in active)
    lost=[r['model'] for r in t if r['eligible'] and r['model']['active'] and not r['model']['stable']]
    groups=Counter(r['category'] for r in records)
    result=dict(draws=len(t),eligible=len(records),active=len(active),wins=wins,rate=wins/len(records),
                unscored=len(t)-len(records),other=sum(r['model']['stable'] and not r['eligible'] for r in t),
                retention=wins/len(active) if active else None,categories=groups,
                lost_by_40ms=sum(r['first_loss_ms']<=40 for r in lost),first=Counter(
                str(r['model']['close'][0]) if r['model']['close'] else 'none' for r in records))
    for label,subset in [('active',active),('lost',[r for r in active if r['category']=='lost']),('stable',[r for r in active if r['category']=='stable'])]:
        if not subset:continue
        def med(side,field):return float(np.median([r[side]['contact'][-1][field] for r in subset]))
        result[label+'_contact']={k:[med('model',k),med('expert',k)] for k in ('radial_mm','angle','speed')}
        result[label+'_contact']['above10']=sum(r['model']['contact'][-1]['radial_mm']>=10 for r in subset)
    return result
def run(out):
    old=describe([out.parent/'forecast115',out.parent/'inference116']);new=describe([out])
    diff=difference(new['wins'],new['eligible'],old['wins'],old['eligible'])
    data=dict(old=old,new=new,difference_pp=diff)
    write(out/'metrics.json',data);print(data)
if __name__=='__main__':run(Path(sys.argv[1]))
