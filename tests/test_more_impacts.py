import json
import numpy as np
import pytest
from scripts.audit_more import audit

def test_rejects_ground_contact_and_early_open(tmp_path):
    root=tmp_path;p=root/'train/1';p.mkdir(parents=True);(root/'transfer').mkdir()
    (root/'plan.json').write_text(json.dumps(dict(groups=2,n=1)))
    (p/'cases.json').write_text(json.dumps([dict(id=0,status='caught',band='near',spec={})]))
    c=np.zeros((30,4));c[:12,3]=1;c[:12,0]=2;c[3,2]=1
    pre=np.ones((3,7));post=np.zeros((6000,4));post[:,3]=1
    def run():
        np.savez(p/'0.npz',contacts=c,pre=pre)
        np.savez(root/'transfer/1_0.npz',post=post)
        audit(root)
    run()
    post[1,1]=1
    with pytest.raises(AssertionError):run()
    post[1,1]=0;pre[-1,6]=-1
    with pytest.raises(AssertionError):run()
