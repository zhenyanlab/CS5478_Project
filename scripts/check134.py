"""Check conditional labels against expert schedules and summarize internal validation."""
from pathlib import Path
import csv,json
import numpy as np
from train134 import aligned
from label134 import schedule

ROOT=Path('results/heavy61_delivery')
OUT=Path('output/mt134')

def read(p):return json.loads(p.read_bytes())

def load_labels():
    with np.load(ROOT/'audit131/features.npz') as f:
        meta=f['meta'];jaw=f['expert'][:,6].astype(int)
    valid=np.isin(meta[:,0],read(ROOT/'forecast115/plan.json')['validation'])
    rows=[];details=[]
    for part in ('local','prepared'):
        with np.load(ROOT/'labels134'/f'{part}.npz') as f:
            rows.append(f['rows']);details.append(f['audit'])
    return meta,jaw,valid,aligned(np.vstack(rows),meta),np.vstack(details)

def audit_labels(meta,jaw,valid,y,details):
    ids=meta[:,0];indices=np.flatnonzero(meta[:,1]==0)
    assert len(indices)==len(set(ids))==10500 and valid[indices].sum()==500
    assert not np.any(np.diff(ids)<0) and np.isfinite(details).all()
    details=details[np.lexsort((details[:,2],details[:,1],details[:,0]))]
    i=0
    for a,b in zip(indices,np.r_[indices[1:],len(ids)]):
        commands=tuple(jaw[a:b])
        assert -1 in commands and commands[-1]==1
        options={}
        for k in range(a,b):
            assert meta[k,1]==k-a and meta[k,2]==meta[a,2]-20*(k-a)
            for h in (1,2,3):
                u=schedule(commands,k-a,h)
                if u is None:
                    assert y[k,h-1]==-1
                    continue
                if u not in options:
                    ident,tick,delay,original,ok,ms,held,free,gap=details[i];i+=1
                    assert (ident,tick,delay,original)==(ids[a],k-a,h,int(u==commands))
                    assert ms%2==0 and 0<ms<=(b-a+5)*20 and held<=501
                    assert ok==int(held==501 and free>=20 and gap>=1)
                    if ok:assert ms>20*(tick+delay)
                    if original:assert ok and ms==meta[a,2]
                    options[u]=ok
                assert options[u]==y[k,h-1]
        assert options[commands]==1
    assert len(details)==i
    stats=dict(unique_replays=i,original=int(details[:,3].sum()),successful=int(details[:,4].sum()))
    for part,m in [('train',~valid),('validation',valid)]:
        lead=y[m];full=lead[(lead>=0).all(1)]
        start=y[m&(meta[:,1]==0)]
        first_close=jaw[m&(meta[:,1]==1)]==1
        retry=np.isin(ids[m&(meta[:,1]==0)],ids[m&(meta[:,1]>1)&(meta[:,3]==1)])
        failed=first_close&(start[:,0]==0)
        assert retry[failed].all()
        stats[part]=dict(windows=len(lead),counts=(lead>=0).sum(0).tolist(),positive=(lead==1).sum(0).tolist(),
            full_hist=np.bincount(full.sum(1),minlength=4).tolist(),
            expert20=int(first_close.sum()),failed_if_held=int(failed.sum()),
            alternate20=int((~first_close&(start[:,0]==1)).sum()),
            start20=int((start[:,0]==1).sum()),start_n=len(start))
    return stats

def read_probe():
    meta,jaw,valid,y,details=load_labels()
    info=read(ROOT/'lead134/fit.json')
    with np.load(ROOT/'lead134/timing.npz') as f:
        np.testing.assert_array_equal(f['meta'],meta[valid])
        np.testing.assert_array_equal(f['target'],y[valid])
        prob=f['prob'];prior=f['prior']
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    np.testing.assert_allclose(prior,(y[~valid]==1).sum(0)/(y[~valid]>=0).sum(0))
    assert info['positive']==[(y[m]==1).sum(0).tolist() for m in (~valid,valid)]
    # At release the previous command is closed. For subsequent ticks use only the preceding command.
    prev=np.where(meta[:,1]==0,1,np.roll(jaw,1))
    group=2*meta[:,1]+(prev>0)
    naive=np.zeros_like(prob)
    results=[]
    for j,ms in enumerate((20,40,60)):
        for k in np.unique(group[valid]):
            x=y[(~valid)&(group==k)&(y[:,j]>=0),j]
            naive[group[valid]==k,j]=x.mean() if len(x) else prior[j]
        keep=y[valid,j]>=0
        truth=y[valid,j][keep];p=prob[keep,j]
        brier=lambda pred:float(((truth-pred)**2).mean())
        b=brier(p)
        np.testing.assert_allclose(b,info['history'][info['best']][f'brier{ms}'],atol=1e-6)
        results.append(dict(ms=ms,n=len(p),positive=int(truth.sum()),brier=b,
                            naive=brier(naive[keep,j]),prior=brier(prior[j]),correct=int(((p>=.5)==truth).sum())))
    start=meta[valid,1]==0
    assert start.sum()==500
    lead=y[valid][start,0];p=prob[start,0]
    assert (lead>=0).all()
    first=dict(positive=int(lead.sum()),correct=int(((p>=.5)==lead).sum()),brier=float(((p-lead)**2).mean()),
               naive=float(((naive[start,0]-lead)**2).mean()))
    ranking=np.argsort(p,kind='stable')
    first['buckets']=[(float(p[k].mean()),int(lead[k].sum())) for k in np.array_split(ranking,5)]
    first['tp']=int(((p>=.5)&(lead==1)).sum())
    first['fp']=int(((p>=.5)&(lead==0)).sum())
    delta=p[lead==1,None]-p[lead==0]
    first['auc']=float((delta>0).mean()+.5*(delta==0).mean())
    decisions={}
    one=valid&(meta[:,1]==1)
    assert np.array_equal(meta[one,0],meta[valid][start,0])
    for name,folder in [('V133','sequence133'),('V134','lead134')]:
        with np.load(ROOT/folder/'features.npz') as f:
            np.testing.assert_array_equal(meta,f['meta'])
            close=f['act'][one,6]>0
        teacher=jaw[one]>0
        decisions[name]=dict(close=int(close.sum()),expert=int(teacher.sum()),match=int((close==teacher).sum()),
            closed_earlier=int((close&~teacher).sum()),open_instead=int((~close&teacher).sum()))
    with (OUT/'probabilities.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('id tick ms_until_expert_contact delay_ms stable predicted clock_and_previous_grip'.split())
        target=y[valid]
        for r,(key,t,ms,_) in enumerate(meta[valid]):
            for j,h in enumerate((20,40,60)):
                if ms>h:w.writerow([key,t,ms,h,target[r,j],prob[r,j],naive[r,j]])
    return results,first,decisions

if __name__=='__main__':
    result=audit_labels(*load_labels())
    print(result)
    (OUT/'labels.json').write_text(json.dumps(result,indent=2),encoding='utf8')
