"""Run with pytest tests/test_grasp_outcome.py. The integration test uses the real 800001 checkpoint."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import sys,json
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import collect_random_positions as cp
from grasp_outcome import record_outcome
from verify_position_data import verify_demo

@pytest.mark.parametrize('bad',[[[0,0,0,0]],[[1,0,0,0]],[[2,1,0,1]],[[0,1,0,0],[2,0,0,1]]])
def test_reject_miss_one_finger_or_ground(bad):
    from types import SimpleNamespace as NS
    fake=NS(model=NS(opt=NS(timestep=.002)))
    with pytest.raises(ValueError,match="first airborne catch"):
        record_outcome(fake,np.zeros((1,7)),bad,None)

def test_800001_real_catch_in_middle_of_command(tmp_path):
    archive=ROOT/'results/heavy61_delivery/random_positions92/local_003.zip'
    if not archive.exists():
        pytest.skip("Requires the original local_003 training archive")
    cp.st.init(cp.mp.Lock())
    with ZipFile(archive) as z:
        row=next(r for r in json.loads(z.read('manifest.json')) if r['group']==800001)
        (tmp_path/'start.npz').write_bytes(z.read('start/800001.npz'))
        with np.load(BytesIO(z.read('demos/800001.npz'))) as src:
            original=dict(src)
    tick=row['release_tick']
    snaps=cp.history(tmp_path,original['pre'],original['approach'],row['strike'],original['contacts'],tick)
    try:
        sample=cp.visual_replay(snaps,tick,original['actions'],original['post'])
    finally:
        if cp._renderer is not None:
            cp._renderer.close()
            cp._renderer=None
    for name in ['times','actions','indices','robot','post']:
        np.testing.assert_array_equal(sample[name],original[name])
    assert len(sample['frames'])==14 and sample['indices'].max()==13
    assert sample['outcome_frames'].shape==(51,256,256,3)
    assert sample['outcome_ms'].tolist()==list(range(134,1135,20))
    assert sample['outcome_action_ms'].tolist()==list(range(140,1121,20))
    assert sample['outcome_contacts'].shape==(501,4)
    assert sample['outcome_contacts'][0,3] and sample['outcome_contacts'][-1,3]
    assert not sample['outcome_contacts'][19:22,3].any()
    assert not sample['outcome_contacts'][:,1].any()
    assert np.any(sample['outcome_frames'][0]!=sample['frames'][-1])
    cp.save_npz(tmp_path/'new.npz',**{**original,**sample})
    with np.load(tmp_path/'new.npz') as saved:
        assert verify_demo(saved,row)['steps']==7
        np.testing.assert_array_equal(saved['outcome_frames'],sample['outcome_frames'])
    assert verify_demo(original,row)['steps']==7
    with pytest.raises(AssertionError):
        verify_demo({**original,**sample,'outcome_frames':sample['outcome_frames'][:-1]},row)
    with pytest.raises(AssertionError):
        verify_demo({**original,**sample,'outcome_ms':sample['outcome_ms']+6},row)
