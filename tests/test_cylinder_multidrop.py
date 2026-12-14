import csv
import numpy as np
from training.cylinder_multidrop import schedule,run


def test_multidrop_schedule_reproducible_and_varied():
    a=schedule(20261331,5)
    assert a==schedule(20261331,5) and a!=schedule(20261332,5)
    assert len({tuple(c['force']) for c in a})==5
    assert len({c['extra_hold_s'] for c in a})==5
    assert all(2<=c['fault_steps']<=4 and 1<=c['extra_hold_s']<=4 for c in a)


def test_physical_pickup_starts_supported_and_finishes_airborne(tmp_path):
    folder=tmp_path/'pickup'
    r=run(folder,None,render=False,pickup_only=True)
    assert r['success'] and r['physical_pickup'] and r['pickup_s']>0
    assert not r['ground_failure'] and r['events']==[]
    rows=list(csv.DictReader((folder/'trace.csv').open()))
    assert any(int(x['ground_contacts'])>0 for x in rows[:100])
    assert int(rows[-1]['ground_contacts'])==0 and int(rows[-1]['bilateral'])==1
    assert float(rows[-1]['object_z'])>.5
    np.testing.assert_allclose(np.diff([float(x['t']) for x in rows]),.002,atol=1e-8,rtol=0)
    assert r['max_speed_m_s']>.01
