"""Audit saved moving-impact trials, train/test isolation and paired evaluation."""
from collections import Counter
import json,sys
from pathlib import Path
import numpy as np

def audit(root):
    plan=json.loads((root/'plan.json').read_text())
    counts={k:Counter() for k in ('train','test')}
    labels=set();test=set();samples=0
    for i in range(plan['groups']):
        split='test' if i%4==0 else 'train'
        p=root/split/str(i)
        rows=json.loads((p/'cases.json').read_text())
        assert [r['id'] for r in rows]==list(range(plan['n']))
        for r in rows:
            status=r['status'];counts[split][status]+=1
            if status not in ('caught','failed'):continue
            k=r['id']
            with np.load(p/f'{k}.npz') as z:
                c=z['contacts'];pre=z['pre']
                assert len(c)==10*len(pre) and np.allclose(pre[:,6],1)
                assert c[:,2].any() and not c[:,1].any()
                hit=np.argmax(c[:,2])
                assert hit<len(c)-10 and c[:hit,3].all() and not c[-10:,:2].any()
                if status=='caught':
                    post=z['post']
                    assert len(post)>=6000 and post[-6000:,3].all() and not post[:,1].any()
            if split=='test':
                test.add((str(i),k));continue
            name=f'{i}_{k}.npz';labels.add(name)
            with np.load(root/'labels'/name) as z:
                n=len(z['y']);samples+=n
                assert str(z['source'])==status and z['images'].shape==(n,8,128,256,3)
                assert z['images'].any() and z['proprio'].shape==(n,8,60)
                assert z['y'].shape==(n,4) and np.isfinite(z['y']).all()
    assert labels=={f.name for f in (root/'labels').glob('*.npz')}
    pilot=root/'pilot'
    meta=json.loads((pilot/'training.json').read_text())
    assert samples==meta['new_samples'] and len(labels)==meta['episodes']
    evaluation=json.loads((pilot/'evaluation.json').read_text())
    metrics={}
    for policy in ('old','new','black'):
        rows=[r for r in evaluation if r['policy']==policy]
        assert len(rows)==len(test) and {(r['group'],r['id']) for r in rows}==test
        assert all(not r['caught'] or (not r['ground'] and r['peak_bilateral_ms']>=12000) for r in rows)
        metrics[policy]=dict(n=len(rows),caught=sum(r['caught'] for r in rows),ground=sum(r['ground'] for r in rows),
            mean_first_five_mm=float(np.mean([r['distance_mm_early'] for r in rows])))
    result=dict(counts=counts,samples=samples,metrics=metrics)
    (root/'audit.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':print(audit(Path(sys.argv[1])))
