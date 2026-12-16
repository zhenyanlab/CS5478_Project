"""Regression checks for offline diagnosis only."""
import csv,sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_contact16 import classify,main,read

def test_interrupted_contact():
    a=np.zeros((501,4),int)
    a[:,3]=1
    assert classify(a)==('稳接',0,True)
    a[6,3]=0
    a[13:19,3]=0
    assert classify(a)==('短暂失力未触地',12,True)
    a[500,1]=1
    a[500,3]=0
    assert classify(a)==('触地',12,False)
    with pytest.raises(ValueError):classify(a[:-1])
    a[0,3]=0
    with pytest.raises(ValueError):classify(a)

def test_axis_swaps():
    from diagnose_native16 import MASKS,combine
    m=np.zeros((8,7))
    e=np.ones_like(m)
    for key in MASKS:
        u=combine(m,e,key)
        np.testing.assert_array_equal(u,np.tile([int(k in key) for k in 'TTTRRRG'],(8,1)))
    assert not m.any() and e.all()

def test_archive_audit():
    out=Path('output/native16-contact')
    if not (out/'audit.json').exists():pytest.skip('Requires completed offline physics audit')
    main()
    with (out/'contacts.csv').open(encoding='utf-8-sig') as f:
        header,*rows=csv.reader(f)
    assert len(rows)==84 and all(len(r)==len(header)==21 for r in rows)
    assert len(set(r[0] for r in rows))==84
    values=read(out/'audit.json')['rows']
    failures=[x for x in values if x['category']=='lost']
    assert len(failures)==50 and sum(x['check']['before_control'] for x in failures)==12
    assert not any(x['check']['post_G'] or x['check']['opened_before'] for x in failures)
    ground=[r for r in rows if r[1]=='触地']
    assert len(ground)==33 and sum(r[18]=='stable' for r in ground)==17
    assert all(r[-1]=='stable' for r in rows)
    assert all(r[8]=='True' for r in rows if r[1]=='短暂失力未触地')
