import numpy as np
import pytest
from scripts.impact_evidence import separation_ms


def test_requires_impact_secure_grip_and_stable_control():
    a=np.zeros((280,5))
    a[:260,1]=a[:260,3]=1
    a[252,4]=1
    actions=np.ones((28,7))
    control=dict(physics_samples=6020,missing_bilateral_samples=0,ground=False,
                 lost_bilateral_at_control_sample=False)
    def check():
        return separation_ms(a,actions,250,252,280,control)
    assert check()==16
    actions[26,6]=.8
    with pytest.raises(ValueError):check()
    actions[26,6]=1
    for i,j in [(252,4),(249,3),(279,2)]:
        a[i,j]=1-a[i,j]
        with pytest.raises(ValueError):check()
        a[i,j]=1-a[i,j]
    control['missing_bilateral_samples']=1
    with pytest.raises(ValueError):check()
