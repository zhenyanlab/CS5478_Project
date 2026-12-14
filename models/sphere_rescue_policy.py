"""Pure RGB8 policy: translation + grip, with no numerical state/previous action."""
import torch
from models.visual_release_policy import VisualReleasePolicy

VERSION="sphere_rescue_rgb8_only_v2"


class SphereRescuePolicy(VisualReleasePolicy):
    def __init__(self):
        super().__init__()
        self.fuse=torch.nn.Linear(128,128)
        self.out[-1]=torch.nn.Linear(64,4)
        del self.mean
        del self.scale

    def forward(self,images,proprio=None):
        # The optional argument is accepted only for shared trainer compatibility.
        # It is deliberately NEVER read. No state, timestep or previous action.
        b,t,h,w,c=images.shape
        if (t,h,w,c)!=(8,128,128,3):raise ValueError("expected eight RGB128 images")
        rgb=images.reshape(b*t,h,w,c).permute(0,3,1,2).float()/255.
        features=self.cnn(rgb).reshape(b,t,128)
        return self.out(self.encoder(self.fuse(features)+self.pos)[:,-1])


def load_sphere_policy(path,device="cpu"):
    saved=torch.load(path,map_location=device,weights_only=True)
    if saved.get("version")!=VERSION:raise ValueError("expected sphere rescue checkpoint")
    model=SphereRescuePolicy().to(device).eval()
    model.load_state_dict(saved["model"])

    @torch.inference_mode()
    def predict(features):
        images=torch.as_tensor(features["images"],device=device).unsqueeze(0)
        return model(images)[0].cpu().numpy().clip(-1,1)
    return model,predict,saved
