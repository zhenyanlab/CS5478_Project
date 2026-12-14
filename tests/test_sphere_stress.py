import numpy as np
from scripts.stress_sphere_rescue import stratified_configs,parameter_row,RANGES


def test_randomization_reproducible_and_seed_changes_scenes():
    a=stratified_configs(20261209,32)
    assert a==stratified_configs(20261209,32)
    b=stratified_configs(20261210,32)
    assert a!=b
    assert len({tuple(parameter_row(c).values()) for c in a})==32
    for c in a:
        for key,value in parameter_row(c).items():
            lo,hi=RANGES[key]
            assert lo-1e-9<=value<=hi+1e-9


def test_each_continuous_axis_covers_all_quartiles():
    rows=[parameter_row(c) for c in stratified_configs(20261209,32)]
    for name,(lo,hi) in RANGES.items():
        x=np.array([r[name] for r in rows])
        if name not in ("fault_time_s","fault_duration_s"):
            counts=np.histogram(x,bins=np.linspace(lo,hi,5))[0]
            np.testing.assert_array_equal(counts,[8,8,8,8])
    assert {r["fault_duration_s"] for r in rows}=={.04,.06,.08,.10}
    directions={(r["release_fx"]>0,r["release_fy"]>0) for r in rows}
    assert len(directions)==4
