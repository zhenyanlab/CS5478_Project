import json
import numpy as np
import pytest
from scripts.audit_moving import audit

def test_rejects_early_open_and_split_leak(tmp_path):
    root=tmp_path
    def save(path,obj):path.write_text(json.dumps(obj))
    save(root/'plan.json',dict(groups=2,n=1))
    c=np.zeros((30,4));c[:10,3]=1;c[:10,0]=2;c[2,2]=1
    pre=np.ones((3,7))
    for group in ('test/0','train/1'):
        p=root/group;p.mkdir(parents=True)
        save(p/'cases.json',[dict(id=0,status='failed')])
        np.savez(p/'0.npz',contacts=c,pre=pre)
    labels=root/'labels';labels.mkdir()
    np.savez(labels/'1_0.npz',source='failed',images=np.ones((1,8,128,256,3),np.uint8),
             proprio=np.zeros((1,8,60)),y=np.zeros((1,4)))
    p=root/'pilot';p.mkdir()
    save(p/'training.json',dict(new_samples=1,episodes=1))
    save(p/'evaluation.json',[dict(policy=k,group='0',id=0,caught=False,ground=True,distance_mm_early=50)
                              for k in ('old','new','black')])
    assert audit(root)['metrics']['new']['caught']==0
    leak=labels/'0_0.npz';leak.touch()
    with pytest.raises(AssertionError):audit(root)
    leak.unlink()
    pre[-1,6]=0
    np.savez(root/'train/1/0.npz',contacts=c,pre=pre)
    with pytest.raises(AssertionError):audit(root)
