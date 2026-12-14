import numpy as np
import pytest
from scripts.audit_intercept import check

def test_requires_sustained_air_catch():
    a=np.zeros((6400,9));a[:,8]=.2;a[:300,3]=1;a[280,4]=1;a[400:,3]=1
    u=np.ones((640,7))
    r=dict(hit=280,free=300,trigger=320,caught=400,no_ball_bilateral_steps=6000)
    check(a,u,r)
    for i,j in [(280,4),(310,1),(380,2),(6300,3)]:
        a[i,j]=1-a[i,j]
        with pytest.raises(AssertionError):check(a,u,r)
        a[i,j]=1-a[i,j]
    u[31,6]=-1
    with pytest.raises(AssertionError):check(a,u,r)
