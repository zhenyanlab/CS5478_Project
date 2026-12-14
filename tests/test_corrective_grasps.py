import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from search_corrective_grasps import measure, proposals


def test_repeated_closes_need_two_real_openings_and_a_failed_closure():
    actions=np.zeros((5,7))
    actions[:,6]=[1,-1,1,-1,1]
    def widths(values):
        return np.interp(np.arange(46), np.arange(6)*10, values)
    evidence=measure(actions,widths([40,39,45,41,48,44]))
    assert evidence["close_ms"]==[40,80]
    assert evidence["missed_close_travel_mm"]==[4]
    assert measure(actions,widths([40,39,45,45,48,44])) is None
    assert measure(actions,widths([40,39,45,41,41.4,40])) is None
    actions[-1,6]=-1
    assert measure(actions,widths([40,39,45,41,48,44])) is None


def test_recovery_can_start_at_release_or_with_the_saved_first_command():
    trials=list(proposals(9001,False))
    assert trials==list(proposals(9001,False))
    assert set(t[0] for t in trials)=={0,1}
    assert all(t[2] is not None for t in proposals(9001,True))
