import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from natural_impacts import group_id
from transport_path import path_for


def test_random_paths_are_replayable_and_split_ids_do_not_overlap():
    cfg=dict(phase=.4,omega=.67,tilt=.7,origin=np.array([.4,0,.5]),first=-225,
             radii=np.array([.12,.19,.08]),center=np.array([.46,0,.61]),yaw=.2,vertical_ratio=1.1)
    start,original=path_for(cfg)
    _,replay=path_for(dict(cfg))
    _,other=path_for(dict(cfg,yaw=-.5))
    np.testing.assert_array_equal(original(start),cfg["origin"])
    np.testing.assert_array_equal(original(0),replay(0))
    assert not np.allclose(original(0),other(0))
    assert group_id("train",400001)%4 != group_id("test",1)%4
