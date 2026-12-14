from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from compare_expert59 import splice
from report_expert59 import angle

def test_splice_preserves_grip_and_future_commands():
    teacher=np.ones((7,7))
    model=-np.ones_like(teacher)
    alt=splice(teacher,model,3,slice(0,3))
    np.testing.assert_array_equal(alt[:3,:3],model[:3,:3])
    np.testing.assert_array_equal(alt[3:],teacher[3:])
    np.testing.assert_array_equal(alt[:,3:],teacher[:,3:])
    assert teacher.min()==1

def test_first_velocity_angles():
    x=np.array([2,0,0])
    assert angle(x,-x)==180
    assert angle(x,np.array([0,1,0]))==90
    assert angle(x,np.zeros(3)) is None
