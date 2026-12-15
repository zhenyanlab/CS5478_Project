"""Compare independent physical trials; the saved input is only for CPU timing."""
import sys,time,subprocess,json
from pathlib import Path
from collections import Counter
from metrics118 import describe,digest,read,write,difference,np

def latency(pt,example):
    from predict114 import torch,Catch
    torch.set_num_threads(1)
    model=Catch(pt)
    with np.load(example,allow_pickle=False) as sample:
        args=sample['rgb'][0],sample['state'][0],int(sample['step'][0])
    for _ in range(15):model(*args)
    ms=[]
    for _ in range(150):
        t=time.perf_counter_ns()
        model(*args)
        ms.append((time.perf_counter_ns()-t)/1e6)
    print(json.dumps(dict(sha=digest(pt),parameters=sum(p.numel() for p in model.model.parameters()),
                          size=pt.stat().st_size,median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                          calls=len(ms),threads=torch.get_num_threads())))

def timing(out):
    result={}
    for p in (out.parent/'alignment118',out):
        result[p.name]=json.loads(subprocess.check_output([sys.executable,__file__,'time',str(p/'catch.pt'),
                                                          str(out.parent/'forecast115/example.npz')]))
    write(out/'cpu.json',result)
    print(result)

def report(path,cpu):
    item=describe([path])
    assert cpu['sha']==digest(path/'catch.pt')
    fit=read(path/'fit.json')
    assert fit['weights']==cpu['sha']
    rows=read(path/'audit/replay.json')['rows']
    raw=read(path/'results.json')['rows']
    losses=[raw[r['index']]['model'] for r in rows if r['category']=='lost']
    item['lost_before_next_action']=sum(m['first_loss_ms']<=m['wait'] for m in losses)
    item['lost_first_200']=sum(m['first_loss_ms']<=200 for m in losses)
    for label in ('stable','lost'):
        subset=[r for r in rows if r['category']==label]
        if subset:
            item[label+'_20ms_before_contact']={
                field:[float(np.median([r[side]['contact'][-2][field] for r in subset])) for side in ('model','expert')]
                for field in ('radial_mm','angle','speed')}
    item.update(cpu=cpu,best=fit['history'][fit['best']],active_rate=item['active']/item['eligible'])
    def first(r,side):
        c=r[side]['close']
        return c[0] if c else None
    # Timing disagreement is descriptive: later actions see different trajectories.
    item['expert_first']=Counter(str(first(r,'expert')) for r in rows)
    item['early_by_category']=Counter(r['category'] for r in rows if first(r,'model') is not None
        and first(r,'expert') is not None and first(r,'model')<first(r,'expert'))
    item['invalid_reasons']=Counter(reason for r in rows if r['category']=='invalid' for reason in r['model']['fail'])
    assert item['wins']+item['categories'].get('lost',0)==item['active']
    return item

def compare(out):
    cpu=read(out/'cpu.json')
    old,new=[report(path,cpu[path.name]) for path in (out.parent/'alignment118',out)]
    diff=difference(new['wins'],new['eligible'],old['wins'],old['eligible'])
    data=dict(old=old,new=new,difference_pp=diff)
    write(out/'metrics.json',data)
    print(json.dumps(data,ensure_ascii=False,indent=2))

if __name__=='__main__':
    if sys.argv[1]=='time':latency(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='cpu':timing(Path(sys.argv[2]))
    elif sys.argv[1]=='compare':compare(Path(sys.argv[2]))
    else:raise SystemExit('usage: metrics119.py {cpu,compare} RUN_DIRECTORY')
