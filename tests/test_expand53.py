import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np,pytest
from audit_expand53 import check
from report53 import paired

def sample():
    post=np.zeros((6040,4));post[40:,3]=1
    fail=post[:40].copy();fail[-1,1]=1
    a=np.zeros((3,7));a[2,0]=1
    return dict(post=post,failed_post=fail,actions=a,failed_actions=np.zeros_like(a),
                skip=2,images=np.ones((1,8,128,256,3),np.uint8),proprio=np.zeros((1,8,60)),y=a[2:,[0,1,2,6]])

def test_corrected_only():
    assert check(sample(),True)==1

@pytest.mark.parametrize('fault',['prefix','ground','short','no_failure','different_start','black','wrong_label'])
def test_invalid(fault):
    z=sample()
    if fault=='prefix':z['skip']=0
    if fault=='ground':z['post'][5,1]=1
    if fault=='short':z['post'][40,3]=0
    if fault=='no_failure':z['failed_post'][-1,1]=0
    if fault=='different_start':z['failed_actions'][0,0]=1
    if fault=='black':z['images'].fill(0)
    if fault=='wrong_label':z['y'].fill(0)
    with pytest.raises(AssertionError):check(z,True)

def test_same_cases():
    a=dict(group='2',id=1,grams=80,caught=False)
    assert paired([a],[dict(a,caught=True)])['gained']==1
    with pytest.raises(AssertionError):paired([a],[dict(a,id=2)])
