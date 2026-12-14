import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import learn_unified_grasp as learner
from extend_paired_grasp import select


def test_fixed_draw_excludes_previous_and_duplicate_groups():
    sample=select([1,2,2,3,4,5],{1,3},3,7)
    assert set(sample)=={2,4,5} and sample==select([5,4,3,2,1],{3,1},3,7)
    with pytest.raises(ValueError):
        select([2,3],{2},2,7)


def test_training_combines_distinct_groups_and_keeps_whole_scenes_in_validation(tmp_path,monkeypatch):
    old=tmp_path/"paired_decisions84"; new=tmp_path/"extra"; out=tmp_path/"learned"
    out.mkdir()
    for folder,ids in ((old,list(range(20))),(new,list(range(20,30)))):
        folder.mkdir()
        (folder/"scenes.json").write_text(json.dumps(dict(groups=ids)))
    def dataset(output,folder):
        groups=np.array(json.loads((folder/"scenes.json").read_text())["groups"]).repeat(2)
        n=len(groups)
        return torch.zeros(n,38),torch.ones(n,4),torch.ones(n),groups,n//2
    partitions=[]
    def optimize(x,y,t,groups,train,valid,epochs):
        partitions.append((set(groups[train]),set(groups[valid])))
        return dict(dummy=1),5,[]
    monkeypatch.setattr(learner,"dataset",dataset)
    monkeypatch.setattr(learner,"optimize",optimize)
    learner.fit(out,new)
    assert partitions[0][0].isdisjoint(partitions[0][1])
    assert partitions[1]==(set(range(30)),set())
    result=json.loads((out/"fit.json").read_text())
    assert result["action_windows"]==60 and result["trajectories"]==30
    (new/"scenes.json").write_text('{"groups":[5]}')
    with pytest.raises(ValueError,match="overlapping"):
        learner.fit(out,new)
