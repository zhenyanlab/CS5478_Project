from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from collect_heavy61 import allocate_quota, diversity_proposal


def test_existing_samples_survive_and_empty_paths_get_priority():
    assert allocate_quota({"a":10,"b":0,"c":1},16) == {"a":10,"b":3,"c":3}


def test_same_pose_proposals_are_repeatable_with_different_impacts():
    base=dict(speed=12.,offset=-.018,z_off=-.015,approach="lateral",ball_mass_kg=.08)
    trials=[diversity_proposal(base,65,48,i) for i in range(40) if i%4 in (0,1)]
    assert all(shift==0 and spec["ball_mass_kg"]==.08 for spec,shift in trials)
    assert len({spec["approach"] for spec,_ in trials})>1
    assert max(spec["speed"] for spec,_ in trials)-min(spec["speed"] for spec,_ in trials)>3
    assert trials[0]==diversity_proposal(base,65,48,0)
