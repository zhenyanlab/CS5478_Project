"""Stratified bootstrap of independent releases, replay checks and diagnostic tables."""
import csv,json
from preclose137 import ROOT,OUT,KEYS,MODES,np,read,digest
NAMES=('横向偏差 mm','相对速度 m/s','夹角偏差 °')
TIMES=('合爪前 60 ms','合爪前 40 ms','合爪前 20 ms','合爪发令时','双指夹回时')

def ranking(x,fail,time):
    # One row per release. Pair the same bootstrap samples across all metrics.
    bad=x[fail];good=x[~fail]
    comp=(bad[:,None]>good[None]).astype(float)+.5*(bad[:,None]==good[None])
    rng=np.random.default_rng(137)
    def weights(n):return rng.multinomial(n,np.ones(n)/n,size=5000)/n
    a,b=weights(len(bad)),weights(len(good))
    res=np.stack([((a@comp[:,:,k])*b).sum(1) for k in range(3)],1)
    match=(time[fail,None]==time[None,~fail])
    return dict(n=len(x),fail=int(fail.sum()),good_median=np.median(good,0).tolist(),bad_median=np.median(bad,0).tolist(),
        auc=comp.mean((0,1)).tolist(),interval=np.percentile(res,[2.5,97.5],axis=0).T.tolist(),
        matched=comp[match].mean(0).tolist(),pairs=int(match.sum()),
        angle_minus_position=np.percentile(res[:,2]-res[:,0],[2.5,97.5]).tolist())

def summarize():
    d=read(OUT/'branches.json')
    src=read(ROOT/'audit/replay.json')
    assert d['source']==src['source']==digest(ROOT/'results.json')
    archive={r['index']:r['model'] for r in src['rows']}
    samples=d['cases']
    series=[];meta=[];changes=[]
    for item in samples:
        i=item['index'];arm=archive[i]
        event=arm['attempts'][-1]+[arm['contact'][-1]]
        assert [e['ms'] for e in event[:4]]==[item['close_ms']-dt for dt in (60,40,20,0)]
        series.append([[e[k] for k in KEYS] for e in event])
        baseline=item['variants']['original']
        for title,ev in zip(TIMES,event):
            if ev['ms']>=0:
                meta.append([i,baseline['category'],title,item['close_ms'],ev['ms'],*[ev[k] for k in KEYS]])
        for kind in ('variants','wide'):
            for j,name in enumerate(KEYS):
                v=item[kind][name]
                changes.append([i,kind,NAMES[j],baseline['category'],v['category'],baseline['measured'][j],
                                v['measured'][j],*v['measured'],v['ms'],v['loss']])
    with (OUT/'observations.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['编号','原结果','观察时刻','末次合爪距脱手ms','采样距脱手ms',*NAMES]);w.writerows(meta)
    with (OUT/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['编号','调整范围','调整目标','原结果','调整后结果','原目标值','调整后目标值',*NAMES,'事件距脱手ms','首次失力距接触ms']);w.writerows(changes)
    outcome=np.array([i['variants']['original']['category'] for i in samples])
    close=np.array([i['close_ms'] for i in samples])
    series=np.array(series)
    stats={}
    for key,fail in [('strict',outcome!='stable'),('ground',outcome=='ground')]:
        stats[key]=[]
        for j,dt in enumerate([60,40,20,0,0]):
            ok=close>=dt
            stats[key].append(ranking(series[ok,j,:],fail[ok],close[ok]))
    stats['branches']=[]
    for kind in ('variants','wide'):
        for j,name in enumerate(KEYS):
            branch=[i[kind][name] for i in samples]
            cat=np.array([x['category'] for x in branch])
            diff=series[:,3,j]-np.array([x['measured'][j] for x in branch])
            assert min(diff)>=-1.e-9
            win=cat=='stable';was=outcome=='stable'
            stats['branches'].append(dict(kind=kind,key=name,reduced=int((diff>1.e-9).sum()),
                median=float(np.median(diff)),stable=int(win.sum()),gain=int((win&~was).sum()),
                lost=int((~win&was).sum()),ground=int((cat=='ground').sum()),miss=int((cat=='miss').sum()),
                invalid=int((cat=='invalid').sum()),saved_ground=int((win&(outcome=='ground')).sum())))
    (OUT/'summary.json').write_text(json.dumps(stats,allow_nan=False,indent=2),encoding='utf8')
    return stats

if __name__=='__main__':
    s=summarize()
    print(s['strict'][2],s['ground'][-1],s['branches'])
