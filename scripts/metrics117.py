"""Summarize the three immutable sets of trials. Independent cohorts, paired replay edits."""
import sys,math,csv,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from pack_position_data import read,write,digest

def wilson(w,n):
    p=w/n;z=1.959964
    center=p+z*z/(2*n);width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(center+d)/(1+z*z/n) for d in (-width,width)]

def difference(w,n,w0,n0):
    p=w/n;q=w0/n0
    a,b=wilson(w,n);c,d=wilson(w0,n0)
    return [100*v for v in (p-q,p-q-math.hypot(p-a,d-q),p-q+math.hypot(b-p,q-c))]

def summary(items):
    cats=Counter(r['category'] for r,p,m in items)
    active=[r for r,p,m in items if m['active']]
    lost=[(r,p,m) for r,p,m in items if r['category']=='lost']
    stats=dict(n=len(items),active=len(active),category=cats,loss40=sum(m['first_loss_ms']<=40 for r,p,m in lost),
               already_lost=sum(m['first_loss_ms']<=m['wait'] for r,p,m in lost),
               invalid=Counter(x for r,p,m in items if r['category']=='invalid' for x in r['model']['fail']))
    for who in ['model','expert']:
        stats[who+'_first']=Counter(str(r[who]['close'][0]) if r[who]['close'] else 'absent' for r,p,m in items)
        stats[who+'_multiple']=sum(len(r[who]['close'])>1 for r,p,m in items)
    for kind in ['lost','stable']:
        part=[r for r,p,m in items if r['category']==kind]
        for who in ['model','expert']:
            v=[r[who]['contact'] for r in part]
            stats[kind+'_'+who]=dict(radial=np.median([x[-1]['radial_mm'] for x in v]),
                angle=np.median([x[-1]['angle'] for x in v]),speed=np.median([x[-1]['speed'] for x in v]),
                radial20=np.median([x[-2]['radial_mm'] for x in v if x[-2]['ms']>=0]),
                above10=sum(x[-1]['radial_mm']>=10 for x in v))
    for name,baseline in [('hold','stable'),('scaled','stable'),('no_turn','hold'),('earlier','hold'),('later','hold')]:
        rows=[p for r,p,m in items if name in p and (name!='hold' or m['active'])]
        stats[name]=dict(n=len(rows),base=sum(p[baseline] for p in rows),variant=sum(p[name] for p in rows),
            saved=sum(p[name] and not p[baseline] for p in rows),broken=sum(not p[name] and p[baseline] for p in rows))
    stats['retry']=dict()
    for which in ['model','expert']:
        for count,tag in [(False,'single'),(True,'multiple')]:
            rows=[m for r,p,m in items if (len(r[which]['close'])>1)==count]
            stats['retry'][which+'_'+tag]=[len(rows),sum(m['active'] for m in rows),sum(m['stable'] for m in rows)]
    return stats

def main(out):
    remap={(r['run'],r['index']):r for r in read(out/'physics.json')}
    assert len(remap)==405
    groups={};rows=[]
    for name in ['wrist114','forecast115','inference116']:
        src=out.parent/name;d=read(src/'results.json');a=read(src/'audit/replay.json')
        assert a['source']==digest(src/'results.json')
        assert d['model']==digest(src/'catch.pt')
        if name!='wrist114':assert d['model']==digest(out.parent/'forecast115/catch.pt')
        items=[]
        for r in a['rows']:
            i=r['index'];p=remap.pop((name,i));m=d['rows'][i]['model']
            assert p['stable']==m['stable'] and m['active']==p['active'] and d['rows'][i]['eligible']
            items.append((r,p,m))
            row=[name,i,r['category'],m.get('first_loss_ms')]
            for who in ['model','expert']:
                c=r[who]['contact']
                row.extend([str(r[who]['close']),*[c[-1][k] if c else '' for k in ['radial_mm','angle','speed']]])
            row.extend([int(p[k]) if k in p else '' for k in ['stable','hold','scaled','no_turn','earlier','later']])
            rows.append(row)
        assert len(items)==d['summary']['eligible']
        groups[name]=items
    assert not remap
    groups['new']=groups['forecast115']+groups['inference116']
    stats={name:summary(items) for name,items in groups.items()}
    old,new=stats['wrist114'],stats['new']
    stats['difference_pp']=difference(new['category']['stable'],new['n'],old['category']['stable'],old['n'])
    stats['retention_pp']=difference(new['category']['stable'],new['active'],old['category']['stable'],old['active'])
    d=read(out/'internal.json')
    delta=np.subtract(d['before']['parts'],d['after']['parts'])
    stats['loss_contribution']=(delta/delta.sum()).tolist()
    write(out/'summary.json',stats)
    with (out/'cases.csv').open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.writer(h)
        writer.writerow(['轮次','编号','分类','失稳毫秒',*[who+k for who in ['模型','专家'] for k in ['合爪时刻ms','首次受力径向偏差mm','倾角度','相对速度mps']],
                         '实际稳接','改常规保持','改两步衰减修正','去追抓旋转_常规保持','提前20ms_常规保持','推迟20ms_常规保持'])
        writer.writerows(rows)
    for k in ['wrist114','new','difference_pp','retention_pp','loss_contribution']:print(k,stats[k])
if __name__=='__main__':main(Path(sys.argv[1]))
