import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_visual_intercept import intercept_velocity,summarize


def test_horizontal_target_changes_the_command_direction():
    zero=np.zeros(3)
    plus=intercept_velocity(zero,np.array([0.,2.,0.]),zero)
    minus=intercept_velocity(zero,np.array([0.,-2.,0.]),zero)
    assert plus[1]>0 and plus[1]==-minus[1] and plus[2]==minus[2]


def test_direction_compares_the_same_in_flight_cases():
    def row(ms,caught,old):
        return dict(caught=caught,old=old,retry=False,before=dict(ms=ms,xy_travel_cm=5.,projected_cm=-2.),
                    after=dict(ms=100,xy_travel_cm=4.,projected_cm=3.))
    report=summarize([row(20,True,False),row(100,False,True)])
    assert report["before"]["n"]==report["after"]["n"]==1
    assert report["gained"]==report["lost"]==1
    assert report["after"]["same_direction"]==1 and report["before"]["same_direction"]==0
