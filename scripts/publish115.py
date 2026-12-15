"""Publish an index over immutable original videos, frame tables and action tables."""
from pathlib import Path
import sys,csv,hashlib,zipfile,io
import numpy as np
from merge109 import chunk,encode,table
from pack_position_data import read,write,digest

def sources(out,k):
    local=(114001<=k<114201 or 115001<=k<119001)
    source=out if k>=115001 else out.parent/'wrist114'
    return source/'chunks'/f'{k}.zip',out/('prepared' if local else 'remote')/f'{k}.npz','local' if local else 'prepared'

def plan_data(out,pilot=False):
    keys=[*range(114001,114501,25),*range(115001,125001,25)]
    if pilot:keys=[114001,114201,115001,119001]
    old=out.parent/'stable109/caught-20037-index.csv'
    previous=table(old.read_bytes())[1:]
    used={j:{r[j] for r in previous} for j in (0,23,24)}
    for name in ['fresh108','round110','round111','lead113','wrist114']:
        for r in read(out.parent/name/'results.json')['rows']:used[23].add(r['state_sha'])
    plan=dict(base=digest(out.parent/'wrist114/catch.pt'),pilot=pilot,batches=[])
    ids=[];rows=[];meta=[];histories=set();paths=[]
    for k in keys:
        raw,p,folder=sources(out,k)
        batch=chunk(raw);src=digest(raw);buf=digest(p)
        assert len(batch['rows'])==25
        with np.load(p) as z:
            assert str(z['source'])==src
            a=z['audit']
            assert a.shape==(25,27) and sum(a[:,3].astype(int))==1
            assert sum(a[:,1].astype(int))+250==len(z['y'])==len(z['u'])
            assert [r[23] for r in batch['rows']]==z['sha'].tolist()
            assert [r[24] for r in batch['rows']]==z['video'].tolist()
        for r,m in zip(batch['rows'],a.tolist(),strict=True):
            key=int(r[0])-109000000
            assert m[0]==r[0] and int(m[1])==r[8] and float(m[2])>=1 and int(m[3])==int(batch['checked']==key)
            assert int(m[6])==r[7] and r[4]<0 and r[5]>=20 and r[9]>=1
            for j in used:
                if str(r[j]) in used[j]:raise ValueError(f'duplicate field {j}: {key}')
                used[j].add(str(r[j]))
            if m[4] in histories:raise ValueError(f'duplicate action history {key}')
            histories.add(m[4])
            rows.append(r);ids.append(int(r[0]));meta.append(m)
        plan['batches'].append([k,folder,buf])
        paths.append([k,raw.relative_to(out.parent).as_posix(),src,buf,batch['checked']+109000000])
        if len(rows)%1000==0:print('verified',len(rows),flush=True)
    if not pilot:assert ids==list(range(109114001,109114501))+list(range(109115001,109125001))
    # Split before windowing. Prior 114 samples were seen by the initial weights.
    candidates=[i for i in ids if i>=109115001]
    validation=set(np.random.default_rng(1150001).choice(candidates,10 if pilot else 500,replace=False).tolist())
    plan['validation']=sorted(validation)
    if pilot:
        write(out/'smoke-plan.json',plan);return
    stats={}
    for name,arr in [('joints',[r[8:15] for r in meta]),('orientation',[r[15:24] for r in meta]),
                     ('velocity',[r[24:27] for r in meta]),('strike',[r[14:17] for r in rows]),
                     ('position',[r[17:20] for r in rows])]:
        values=np.asarray(arr,float)
        assert np.isfinite(values).all()
        _,counts=np.unique(values.round(4),axis=0,return_counts=True)
        stats[name]=dict(unique=len(counts),max_count=int(counts.max()),percentiles=np.percentile(values,[5,50,95],axis=0).round(5).tolist())
        assert len(counts)>.995*len(rows)
    stats.update(n=len(rows),chase=sum(r[8] for r in rows),multi=sum(r[9]>1 for r in rows),
        correction=sum(int(m[5])>0 for m in meta),checks=sum(int(m[3]) for m in meta),
        spin_p05_p50_p95=np.percentile([float(m[7]) for m in meta],[5,50,95]).tolist())
    assert stats['checks']==420 and len(ids)-len(validation)==10000
    headers=table((out.parent/'wrist114/index.csv').read_bytes())[0]
    manifest=[[*headers,'批包路径（相对 heavy61_delivery）','用途','数据来源','实际完全脱离最大间隙_mm','接触后修正步数','抽查']]
    for j,(r,m) in enumerate(zip(rows,meta)):
        manifest.append([*r,paths[j//25][1],'验证' if int(r[0]) in validation else '训练','114' if int(r[0])<109115001 else '115',m[2],m[5],m[3]])
    (out/'index.csv').write_bytes(encode(manifest))
    (out/'shards.csv').write_bytes(encode([['首条短号','路径','原包SHA256','特征SHA256','抽查编号'],*paths]))
    assert len(table((out/'index.csv').read_bytes()))==10501
    plan.update(index=digest(out/'index.csv'),shards=digest(out/'shards.csv'))
    write(out/'quality.json',stats);write(out/'plan.json',plan)
    print('verified',len(rows),'multi',stats['multi'],'post-control',stats['correction'],'checks',stats['checks'])
if __name__=='__main__':plan_data(Path(sys.argv[1]),'--pilot' in sys.argv)
