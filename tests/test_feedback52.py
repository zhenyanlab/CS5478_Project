import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np,pytest,torch
from feedback52 import action
from audit_feedback52 import summarize
from direct52 import load_direct,CylinderFusionPolicy

def test_reselection_changes_command_and_exhaustion_holds():
    bank=[dict(y=torch.tensor([[x,0.,0.,1.]])) for x in (-1.,1.)]
    assert action(bank,0,0)[0]==-1 and action(bank,1,0)[0]==1
    np.testing.assert_array_equal(action(bank,1,1),[0,0,0,0,0,0,1])

def test_feedback_requires_new_decisions():
    rows=[dict(group='2',id=1,mode=m,latency_ms=[8],choices=[0,0],caught=False,ground=True,peak_ms=0,grams=80)
          for m in ('old','fixed','feedback','black')]
    with pytest.raises(AssertionError):summarize(rows)
    for r in rows[2:]:r['latency_ms'].append(8)
    assert summarize(rows)['feedback']['caught']==0

def test_direct_checkpoint_and_output_bounds(tmp_path):
    model=CylinderFusionPolicy()
    model.out[-1].weight.data.zero_()
    model.out[-1].bias.data.copy_(torch.tensor([2.,-2.,.5,-.1]))
    p=tmp_path/'model.pt'
    torch.save(dict(version='direct52',model=model.state_dict()),p)
    pred=load_direct(p,'cpu')
    a=pred(dict(images=np.zeros((8,128,256,3),np.uint8),proprio=np.zeros((8,60),np.float32)))
    np.testing.assert_array_equal(a,[1,-1,.5,-1])
