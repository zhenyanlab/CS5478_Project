import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from policy55 import check_fix
from collect55 import candidates
import numpy as np,pytest

def example(n):
    old=np.zeros((4,7));a=old.copy();a[n,1]=.2
    p=np.zeros((6040,4));p[40:,3]=1
    fail=p[:40].copy();fail[-1,1]=1
    return dict(skip=n,actions=a,post=p,failed_actions=old.copy(),failed_post=fail.copy(),
                y=a[n:][:,[0,1,2,6]],proprio=np.zeros((4-n,8,60)),
                images=np.ones((4-n,8,128,256,3),np.uint8)),dict(actions=old,post=fail)

@pytest.mark.parametrize('n',[1,2])
def test_prefix(n):
    z,old=example(n);check_fix(z,old,n)
    for a in candidates(old['actions'],z['actions'],n,np.random.default_rng(1)):
        np.testing.assert_array_equal(a[:n],old['actions'][:n])
        assert np.abs(a).max()<=1

@pytest.mark.parametrize('fault',['invented','drift','floor','label','short','not_failed'])
def test_reject(fault):
    z,old=example(2)
    if fault=='invented':z['failed_actions'][0,0]=.01
    if fault=='drift':z['post'][19,0]=1
    if fault=='floor':z['post'][30,1]=1
    if fault=='label':z['y']=z['actions'][:,[0,1,2,6]]
    if fault=='short':z['post'][40,3]=0
    if fault=='not_failed':old['post'][-1,1]=z['failed_post'][-1,1]=0
    with pytest.raises(AssertionError):check_fix(z,old,2)
