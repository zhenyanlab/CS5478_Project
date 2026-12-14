import json
import pytest
from scripts.impact_stability import run
from scripts.audit_impact_stability import audit

def test_real_paired_hold_and_collision(tmp_path):
    p=tmp_path/'trial'
    run(p,1,1,20261210)
    result=audit(p)
    assert not result['20']['unready']
    assert not result['20']['miss']
    with pytest.raises(FileExistsError):run(p,1,1,20261210)
    reports=json.loads((p/'impact.json').read_text())
    reports[0]['20']['hit']=False
    (p/'impact.json').write_text(json.dumps(reports))
    with pytest.raises(AssertionError):audit(p)
