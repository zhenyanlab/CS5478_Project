import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_regrasp_attempts import RetryGrip,openings


def test_no_contact_retries_repeatedly_and_contact_adjusts_closing():
    r=RetryGrip()
    assert [r.update(j,False) for j in range(7)]==[1.,-1.,-1.,1.,-1.,-1.,1.]
    r=RetryGrip()
    assert [r.update(j,t) for j,t in enumerate([False,True,False,True])]==[1.,1.,-1.,1.]


def test_reopening_is_measured_from_actual_finger_travel():
    a=np.zeros((4,7))
    a[:,6]=[1,-1,-1,1]
    ap=np.ones(34)*12
    ap[15:31]=np.linspace(11,17,16)
    ends,dist=openings(a,ap)
    assert ends==[3] and dist==[6.]
    assert openings(a,np.ones(34))[1]==[0.]
