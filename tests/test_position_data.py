from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from collect_random_positions import crossing_path, schedule, strike
from pack_position_data import package,write
from strict_airborne_data import airborne_ms,is_clear
from verify_position_data import check_impact,spatial


def test_24_balanced_buckets_and_random_launch_positions():
    rng=np.random.default_rng(9)
    counts=Counter({0:2,1:1})
    jobs=schedule(counts,2,192)
    assert len(jobs)==45 and counts+Counter(jobs)==Counter({b:2 for b in range(24)})
    for bucket in range(24):
        s=strike(rng,bucket)
        check_impact(dict(bucket=bucket,strike=s,impact_xyz=[.4,0,.5],
                          impact_velocity=[.03,0,0],trials=3,releases=1,launches=2))
        assert s["offset"]!=strike(rng,bucket)["offset"]
    with pytest.raises(AssertionError):
        check_impact(dict(bucket=23,strike=dict(s,ball_mass_kg=.05)))


def test_crossing_reference_covers_heights_and_moves_beyond_impact():
    rng=np.random.default_rng(7)
    hand=np.array([.38,.16,.6])
    pinch=hand-[0,0,.103]
    layers=set()
    for _ in range(64):
        goal,steps,target=crossing_path(rng,hand,pinch)
        np.testing.assert_allclose(target(steps-5)-hand+pinch,goal)
        assert np.linalg.norm(target(steps+1)-target(steps))>0.
        assert .4<goal[0]<.52 and abs(goal[1])<.09
        layers.add(int(np.searchsorted([.46,.54],goal[2])))
    assert layers=={0,1,2}


def test_actual_flight_excludes_counterfactual_closed_grip_and_disjoint_intervals():
    contacts=np.zeros((22,4),int)
    contacts[0]=[2,0,1,1]
    post=np.zeros((12,4),int)
    post[-1]=[2,0,0,1]
    assert airborne_ms(contacts,post,2)==24
    post[2,0]=1
    assert airborne_ms(contacts,post,2)==16
    assert not is_clear(dict(free_ms=16,max_gap_mm=10.))
    assert not is_clear(dict(free_ms=20,max_gap_mm=.99))
    assert is_clear(dict(free_ms=20,max_gap_mm=1.))
    post[-1,1]=1
    with pytest.raises(AssertionError):
        airborne_ms(contacts,post,2)
    post[-1,1]=0
    post[4,3]=1
    with pytest.raises(AssertionError):
        airborne_ms(contacts,post,2)


def test_position_histogram_counts_all_27_regions():
    rows=[dict(impact_xyz=[x,y,z],impact_velocity=[.03,.04,.02])
          for x in (.32,.45,.58) for y in (-.15,.01,.21) for z in (.38,.51,.62)]
    report=spatial(rows)
    assert report["occupied_regions"]==27 and report["least_populated"]==1


def test_partial_pack_cannot_replace_complete_archive(tmp_path):
    (tmp_path/"rows").mkdir()
    (tmp_path/"demos").mkdir()
    (tmp_path/"train/1").mkdir(parents=True)
    write(tmp_path/"rows/1.json",dict(group=1,bucket=1,success=True,close_ms=[20]))
    write(tmp_path/"rows/2.json",dict(group=2,bucket=0,success=False))
    (tmp_path/"demos/1.npz").write_bytes(b"sample")
    (tmp_path/"train/1/start.npz").write_bytes(b"checkpoint")
    dest=tmp_path/"archive.zip"
    jobs=[[1,1],[2,0]]
    result=package(tmp_path,tmp_path,dest,jobs)
    assert result["successes"]==1 and result["paths"]==2
    original=dest.read_bytes()
    with ZipFile(dest) as z:
        assert sorted(z.namelist())==["demos/1.npz","manifest.json","start/1.npz"]
    with pytest.raises(AssertionError):
        package(tmp_path,tmp_path,dest,jobs*2)
    (tmp_path/"demos/1.npz").unlink()
    with pytest.raises(FileNotFoundError):
        package(tmp_path,tmp_path,dest,jobs)
    assert dest.read_bytes()==original
