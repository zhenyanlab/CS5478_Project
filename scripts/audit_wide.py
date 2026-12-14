"""Verify wide transport demonstrations and independent selector evaluation."""
import json,sys
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def audit(root):
    w=root/'wide49';sol=w/'solutions';cfg=read(w/'plan.json')
    spans=[];eligible=total=windows=0;groups=set();selected=set()
    for i in cfg['ids']:
        p=w/'train'/str(i);motion=read(p/'motion.json')
        assert motion['valid'] and motion['stable'] and motion['control']
        spans.append(motion['span'])
        rows=read(p/'cases.json');assert len(rows)==cfg['n'];total+=len(rows)
        ready=sorted((r for r in rows if r['status']=='eligible'),key=lambda r:r['rank'])
        eligible+=len(ready)
        selected.update((str(i),r['id']) for r in ready[:3])
    summary=read(sol/'search.summary.json')
    assert len(summary)==len(selected)
    verified=[]
    for key,limit,ok,_ in summary:
        group,k=key.split('_');assert (group,int(k)) in selected and limit==10
        selected.remove((group,int(k)))
        if not ok:continue
        p=sol/'examples'/key;r=read(p/'solver.json')['expert']
        a=np.load(p/'physics.npy');actions=np.load(p/'trace.npz')['action']
        hit,free,t,caught=[r[k] for k in ('hit','free','trigger','caught')]
        assert hit<free<=t-10<caught and a[hit,4] and a[:hit,3].all()
        assert not a[free:t,1:3].any() and not a[:,2].any() and a[:,8].min()>.036
        assert np.allclose(actions[:t//10,6],1) and r['post_loss_opening']==10
        assert a[caught:,3].all() and len(a)-caught>=6000 and r['no_ball_bilateral_steps']==6000
        assert np.all(np.ptp(a[:hit,5:8],axis=0)>[.22,.47,.16])
        with np.load(p/'expert.npz') as f:
            n=r['examples'];assert f['images'].shape==(n,8,128,256,3) and f['proprio'].shape==(n,8,60)
            np.testing.assert_allclose(f['y'],actions[t//10:t//10+n][:,[0,1,2,6]])
            windows+=n
        groups.add(group);verified.append(key)
    result=dict(total=total,eligible=eligible,searched=len(summary),verified=verified,groups=len(groups),windows=windows,
                span_min=np.min(spans,axis=0).tolist(),span_max=np.max(spans,axis=0).tolist())
    ev=root/'selector49/evaluation.json'
    if ev.exists():
        rows=read(ev);metrics={}
        for split,n in [('train',18),('held_out',26),('wide',36)]:
            sub=[r for r in rows if r['split']==split]
            assert len(sub)==len({(r['group'],r['id']) for r in sub})==n
            assert all(not r['caught'] or (not r['ground'] and r['peak_ms']>=12000) for r in sub)
            metrics[split]=dict(n=n,caught=sum(r['caught'] for r in sub))
        result['selector']=metrics
    (w/'audit.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':audit(Path(sys.argv[1]))
