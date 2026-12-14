import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from imitate_verified_catches import check_positive, train


def test_only_verified_airborne_grasps_are_accepted():
    catch = np.array([[0,0,0,0],[2,0,0,1]])
    check_positive(catch, catch.copy())
    ground = np.array([[0,0,0,0],[2,1,0,1]])
    with pytest.raises(ValueError):
        check_positive(ground, ground)
    with pytest.raises(AssertionError):
        check_positive(catch, ground)


def test_all_positive_branches_count_without_overweighting_a_repeated_scene(tmp_path):
    data = tmp_path/"data"
    data.mkdir()
    entries = []
    for group,count,target in [(1,3,.5),(2,1,-.5)]:
        names = [str(i) for i in range(count)]
        np.savez(data/f"{group}.npz", names=names,lengths=np.ones(count,dtype=int),
                 robot=np.zeros((count,8,54)),x=np.zeros((count,312)),base=np.zeros((count,3)),
                 y=np.full((count,3),target))
        entries.append((tmp_path,group,names))
    report = train(tmp_path, entries, "all")
    assert report["scenes"]==2 and report["trajectories"]==4 and report["steps"]==4
    assert torch.allclose(torch.load(tmp_path/"all.pt", weights_only=True)["bias"],torch.zeros(3))
