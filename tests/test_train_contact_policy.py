import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_contact_policy import strict_catch


def test_only_airborne_rescues_count():
    trace=np.zeros((6010,4),dtype=int)
    trace[10:,0]=2
    trace[10:,3]=1
    assert strict_catch(trace,1,True)
    assert not strict_catch(trace,1,False)
    assert not strict_catch(trace[5:],1,True)
    trace[0,1]=1
    assert not strict_catch(trace,11,True)
    trace[0,1]=0
    trace[-1,3]=0
    assert not strict_catch(trace,11,True)
