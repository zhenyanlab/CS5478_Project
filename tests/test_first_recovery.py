import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from first_recovery import MotionCatch,first_action_penalty,vision_loss,torch


def test_first_penalty_only_uses_actual_first_command():
    pred=torch.zeros(3,5,4,requires_grad=True)
    target=torch.ones_like(pred)
    first=torch.tensor([False,True,False])
    first_action_penalty(pred,target,first).backward()
    assert pred.grad[1,0].abs().sum()>0
    assert not pred.grad[[0,2]].any() and not pred.grad[:,1:].any()


def test_motion_loss_masks_offscreen_and_preserves_time_order():
    grid=torch.tensor([[0.,0.],[4.,0.],[8.,0.]])
    uv=torch.tensor([[[0.,0.],[4.,0.],[8.,0.]]],requires_grad=True)
    logits=torch.zeros(1,3,3)
    good=vision_loss(logits,uv,uv.detach(),grid)
    assert good<vision_loss(logits,uv.flip(1),uv.detach(),grid)
    assert vision_loss(logits,uv,torch.full_like(uv,float("nan")),grid)==0


def test_motion_inference_uses_rgb_and_robot_only():
    model=MotionCatch(256).eval()
    torch.set_num_threads(2)
    rgb=torch.zeros(1,8,256,256,3,dtype=torch.uint8)
    with torch.inference_mode():
        plan,geom,_,uv=model.with_motion(rgb,torch.zeros(1,8,54))
    assert plan.shape==(1,5,4) and geom.shape==(1,16)
    torch.testing.assert_close(uv[:,0],uv[:,-1])
