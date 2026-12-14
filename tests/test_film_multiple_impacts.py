from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from film_multiple_impacts import outcome_label, transport


def test_catch_then_slip_and_ground_are_labeled_separately():
    assert len({outcome_label("caught",1,0),outcome_label("caught",0,0),outcome_label("caught",0,1)})==3
    assert outcome_label("ground",0,0)==outcome_label("caught",0,1)


def test_transport_changes_arm_position_between_impacts():
    trajectory=np.stack([transport(t) for t in np.linspace(0,7,100)])
    assert np.ptp(trajectory,axis=0)[1]>.30
