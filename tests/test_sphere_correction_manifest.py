from scripts.collect_sphere_corrections import build_manifest
from scripts.stress_sphere_rescue import stratified_configs


def test_correction_manifest_retires_failures_without_new_test_leakage():
    source=dict(seeds=dict(train=20261241),train=stratified_configs(20261241,64))
    retired=[dict(config=c,success=i%2==0) for i,c in enumerate(stratified_configs(20261243,24))]
    m=build_manifest(source,retired)
    assert m["test"]==stratified_configs(20261264,32)
    assert m["validation"]==stratified_configs(20261262,24)
    assert m["train"][:64]==source["train"]
    ids={s:{c["scene_id"] for c in m[s]} for s in ("train","validation","test")}
    assert not ids["train"]&ids["test"] and not ids["train"]&ids["validation"]
    assert not ids["validation"]&ids["test"]
    assert {r["config"]["scene_id"] for r in retired if not r["success"]}<=ids["train"]
    assert not {r["config"]["scene_id"] for r in retired if r["success"]}&ids["train"]
    assert len(ids["train"])==64+64+32+12


def test_active_hold_manifest_preserves_training_and_uses_fresh_splits():
    from scripts.train_sphere_active_hold import build_manifest as active_manifest
    parent=build_manifest(dict(seeds=dict(train=20261241),train=stratified_configs(20261241,64)),[])
    m=active_manifest(parent)
    assert m['train'][:len(parent['train'])]==parent['train']
    assert m['test']==stratified_configs(20261293,32)
    assert all(c['hold_mode']=='visual' and c['hold_sample_stride']==25 for c in m['validation'])
    previous_eval={c['scene_id'] for s in ('validation','test') for c in parent[s]}
    ids={s:{c['scene_id'] for c in m[s]} for s in ('train','validation','test')}
    assert not previous_eval.intersection(set.union(*ids.values()))
    assert sum(map(len,ids.values()))==len(set.union(*ids.values()))
