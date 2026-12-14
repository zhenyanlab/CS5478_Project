"""Eight global/local RGB pairs + synchronized 60-D state/2-D image geometry."""
import torch
from models.visual_release_policy import VisualReleasePolicy
from training.cylinder_fusion import NUMERIC_DIM

VERSION='cylinder_rgb8_global_crop_state60_v1'


class CylinderFusionPolicy(VisualReleasePolicy):
    def __init__(self):
        super().__init__()
        self.mean=torch.zeros(NUMERIC_DIM)
        self.scale=torch.ones(NUMERIC_DIM)
        self.fuse=torch.nn.Linear(256+NUMERIC_DIM,128)
        self.out[-1]=torch.nn.Linear(64,4)

    def forward(self,images,proprio):
        b,t,h,w,c=images.shape
        if (t,h,w,c)!=(8,128,256,3) or proprio.shape!=(b,8,NUMERIC_DIM):
            raise ValueError('expected eight global|crop RGB pairs and eight 60-D states')
        # Same CNN weights encode both views; they are two views of ONE exposure.
        parts=torch.stack([images[:,:,:,:128],images[:,:,:,128:]],dim=2)
        rgb=parts.reshape(b*t*2,128,128,3).permute(0,3,1,2).float()/255.
        visual=self.cnn(rgb).reshape(b,t,256)
        state=((proprio-self.mean)/self.scale).clamp(-10,10)
        return self.out(self.encoder(self.fuse(torch.cat([visual,state],dim=-1))+self.pos)[:,-1])


def initialize_from_image_policy(model,source):
    """Initially reproduce the old global-image policy; learn new branches subsequently."""
    model.cnn.load_state_dict(source.cnn.state_dict())
    model.encoder.load_state_dict(source.encoder.state_dict())
    model.out.load_state_dict(source.out.state_dict())
    with torch.no_grad():
        model.pos.copy_(source.pos)
        model.fuse.weight.zero_();model.fuse.weight[:,:128].copy_(source.fuse.weight)
        model.fuse.bias.copy_(source.fuse.bias)
    return model


def load_cylinder_fusion_policy(path,device='cpu'):
    saved=torch.load(path,map_location=device,weights_only=True)
    if saved.get('version')!=VERSION:raise ValueError('incompatible cylinder fusion checkpoint')
    model=CylinderFusionPolicy().to(device).eval();model.load_state_dict(saved['model'])
    @torch.inference_mode()
    def predict(features):
        images=torch.as_tensor(features['images'],device=device).unsqueeze(0)
        state=torch.as_tensor(features['proprio'],device=device).unsqueeze(0)
        return model(images,state)[0].cpu().numpy().clip(-1,1)
    return model,predict,saved
