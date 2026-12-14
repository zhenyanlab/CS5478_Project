import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from calibrate_intercept_response import HORIZONS
from evaluate_timed_intercept import ArrivalPlanner,GatedGrip,MIN_CMD,MAX_CMD


def response():
    coef=np.zeros((7,len(HORIZONS),3))
    for j in range(3):
        coef[4+j,:,j]=HORIZONS
    return ArrivalPlanner(dict(coef=coef.tolist(),finger_speed=.5,grip_nominal=.02))


def test_choose_a_reachable_intercept_under_fixed_limits():
    req=np.tile([.10,0.,0.],(6,1))
    m=response()
    u=m.command(req)
    assert 0<u[0]<=1 and np.allclose(u[1:],0.)
    assert np.all(u>=MIN_CMD) and np.all(u<=MAX_CMD)
    off=np.tile([.8,0.,0.],(6,1))
    assert not m.near_at_closure(off,u,off[0],.035)
    assert m.near_at_closure(np.zeros((6,3)),np.zeros(3),np.zeros(3),.035)


def test_grip_waits_for_a_new_chance_and_can_retry_again():
    g=GatedGrip()
    decisions=[g.act(j,False,j in (4,8)) for j in range(9)]
    assert decisions==[1,1,-1,-1,1,1,-1,-1,1]
