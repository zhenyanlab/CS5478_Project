import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from distill_second_intercepts import head,inputs
from search_second_intercepts import AIMS


def test_retry_head_uses_observed_state_and_starts_with_finite_features():
    pred=np.zeros(6);robot=np.zeros(54);prev=np.zeros(7);prev[6]=-1
    vec=inputs(pred,robot,1,0,prev)
    assert vec.shape==(16,) and vec[-2]==-1
    assert head()(torch.from_numpy(vec)).shape==(4,)


def test_retry_search_changes_intercept_and_axial_target():
    assert len({h for h,_ in AIMS})>=3
    assert min(a for _,a in AIMS)<0<max(a for _,a in AIMS)
