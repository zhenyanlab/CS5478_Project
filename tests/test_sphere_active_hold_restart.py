import pytest
from scripts.train_sphere_active_hold import run


def test_restart_refuses_before_overwriting_experiment_evidence(tmp_path):
    out=tmp_path/'existing'
    out.mkdir()
    files={'manifest.json':b'{"frozen":true}', 'source_hashes.json':b'preserve exact bytes',
           'pipeline.json':b'{"completed":["train"]}'}
    for name,value in files.items():(out/name).write_bytes(value)
    with pytest.raises(FileExistsError,match='evidence must not be overwritten'):
        run(out,tmp_path/'missing_source')
    assert {p.name:p.read_bytes() for p in out.iterdir()}==files
