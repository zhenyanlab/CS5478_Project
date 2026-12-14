import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_pursuit_geometry import errors
from fit_diverse_pursuit import ridge


def test_geometry_error_units_for_position_and_velocity():
    a=torch.tensor([[.3,.4,0.,0.,0.,-.75]])
    torch.testing.assert_close(torch.tensor(errors(a,torch.zeros_like(a))),torch.tensor([50.,.75]))


def test_ridge_preserves_constant_bias_and_folds_into_existing_readout():
    torch.manual_seed(72)
    x=torch.randn(32,6,dtype=torch.float64)
    y=torch.randn(32,3,dtype=torch.float64)
    h=ridge(x,y,.1)
    w=torch.randn(3,6,dtype=x.dtype)
    b=torch.arange(3,dtype=x.dtype)
    separate=x@w.T+b+(x-h["center"])@h["weight"]+h["bias"]
    folded=x@(w+h["weight"].T).T+b+h["bias"]-h["center"]@h["weight"]
    torch.testing.assert_close(separate,folded)
    constant=ridge(x,torch.ones_like(y),1.)
    assert not constant["weight"].any()
    assert (constant["bias"]==1).all()

def test_recording_loss_preserves_the_fitted_head():
    from fit_initial_translation import train_head
    torch.manual_seed(72)
    x=torch.randn(3,314)
    base=torch.zeros(3,3)
    goal=torch.tensor([[.1,.2,.3],[-.3,.3,-.1],[.4,-.3,.2]])
    rotation=torch.eye(3).repeat(3,1,1)
    history=[]
    plain=train_head(x,base,rotation,goal)
    traced=train_head(x,base,rotation,goal,loss_history=history)
    for k in plain:
        torch.testing.assert_close(plain[k],traced[k],rtol=0,atol=0)
    assert history[0]["step"]==0 and history[-1]["step"]==200
    for h in history:
        components=sum(h[k] for k in ("xyz","weighted_direction","path","regularization"))
        assert abs(components-h["total"])<1e-6
