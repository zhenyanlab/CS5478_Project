import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_retry_expansion import audit_archive,check_groups
from diversify_retries import choose, bins
from expand_corrective_data import package


def impact(g,angle=0.):
    return dict(group=g,span=[.22,.35,.11],original="expert_failed",
                strike=dict(ball_mass_kg=.08,heading_rad=angle,speed=11.,
                            offset=0.,z_off=-.015,elevation_rad=-.08))


def test_planning_favors_rare_angles_and_uses_no_candidate_success_labels():
    reference=[impact(i) for i in range(20)]
    pool=[impact(100),impact(101,-.1),impact(102,2.)]
    assert bins(pool[1])[0]//3 == 7
    selection=choose(pool,reference,2,99)
    assert set(selection)=={101,102}
    pool[0]["original"]="demonstration"
    assert choose(pool,reference,2,99)==selection
    with pytest.raises(ValueError):
        choose(pool,reference,4,99)


def test_batch_guard_rejects_old_groups_and_duplicates():
    spec=dict(groups=[1],excluded=[3],decision_ms=0,ball_grams=80)
    row=dict(group=1,previous=False,trials=8)
    check_groups(spec,[row],set())
    with pytest.raises(AssertionError):
        check_groups(spec,[row],{1})
    spec["groups"]=[1,1]
    with pytest.raises(AssertionError):
        check_groups(spec,[row,row],set())


def test_pack_readback_and_reject_ground_black_or_extra_file(tmp_path):
    for name in ("demos","aperture"):
        (tmp_path/name).mkdir()
    (tmp_path/"scenes.json").write_text(json.dumps(dict(groups=[1],excluded=[],seed=7,
                                                       decision_ms=0,ball_grams=80)))
    (tmp_path/"impacts.json").write_text(json.dumps([impact(1)]))
    rows=[dict(group=1,previous=False,trials=1,success=True,shared_first=False,catch_ms=32,
               close_ms=[20],openings_mm=[10.],missed_close_travel_mm=[])]
    np.save(tmp_path/"aperture/1.npy",np.arange(17.))
    frames=np.zeros((9,256,256,3),np.uint8)
    frames[:,10:90]=100
    frames[1,150]=125
    post=np.zeros((16,4))
    post[-1,3]=1
    actions=np.zeros((2,7))
    actions[:,6]=[-1,1]
    def pack():
        np.savez(tmp_path/"demos/1.npz",frames=frames,indices=np.arange(8)+np.arange(2)[:,None],
                 robot=np.zeros((2,8,54)),actions=actions,post=post,decision_step=0,grams=80)
        package(tmp_path,rows)
        return audit_archive(tmp_path,set())
    assert pack()["action_windows"]==2
    with ZipFile(tmp_path/"corrections.zip","a") as z:
        z.writestr("demos/stray.npz",b"unexpected")
    with pytest.raises(AssertionError):
        audit_archive(tmp_path,set())
    post[-1,1]=1
    with pytest.raises(AssertionError):
        pack()
    post[-1,1]=0
    frames[4]=0
    with pytest.raises(AssertionError):
        pack()
