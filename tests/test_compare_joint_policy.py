import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from compare_joint_policy import branch_features
from learn_unified_grasp import features,network,loss
from learn_intercept_vision import MotionReader


def test_batched_features_equal_single_tick_inference():
    torch.manual_seed(11)
    marks=torch.randn(4,8,8);pred=torch.randn(4,6);robot=torch.randn(4,8,54)
    ticks=torch.tensor([0,1,7,41])
    expected=torch.stack([features(m,p,r,int(t)) for m,p,r,t in zip(marks,pred,robot,ticks)])
    torch.testing.assert_close(branch_features(marks,pred,robot,ticks),expected)


def test_action_loss_updates_detector_only_when_unfrozen():
    torch.manual_seed(12)
    rgb=torch.randint(255,(8,256,256,3),dtype=torch.uint8)
    robot=torch.randn(1,8,54);ticks=torch.tensor([1])
    for update in (False,True):
        reader=MotionReader().requires_grad_(update)
        head=network(38)
        before=reader.detector[0].weight.detach().clone()
        opt=torch.optim.SGD([*reader.parameters(),*head.parameters()],lr=.01)
        marks=reader.marks(rgb)[None]
        pred=reader.predict(reader.vector(marks,robot,ticks))
        y=head(branch_features(marks,pred,robot,ticks))
        loss(y,torch.ones(1,4),torch.ones(1)).mean().backward()
        opt.step()
        assert torch.isfinite(reader.detector[0].weight).all()
        assert (not torch.equal(before,reader.detector[0].weight))==update
