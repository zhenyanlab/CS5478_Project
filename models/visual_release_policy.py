"""Larger RGB8 + proprioception policy. Random initialization, no GT object state."""
import numpy as np
import torch
from training.visual_release import VERSION, IMAGE_SIZE, WINDOW


class VisualReleasePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(34))
        self.register_buffer("scale", torch.ones(34))
        layers = []
        for a,b in ((3,16),(16,32),(32,64),(64,128)):
            layers += [torch.nn.Conv2d(a,b,3,stride=2,padding=1), torch.nn.ReLU()]
        self.cnn = torch.nn.Sequential(*layers, torch.nn.AdaptiveAvgPool2d((4,4)),
                                       torch.nn.Flatten(), torch.nn.Linear(128*4*4,128), torch.nn.ReLU())
        self.fuse = torch.nn.Linear(128+34,128)
        self.pos = torch.nn.Parameter(torch.zeros(WINDOW,128))
        layer = torch.nn.TransformerEncoderLayer(128,4,512,dropout=0.,batch_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
        self.out = torch.nn.Sequential(torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Linear(64,3))

    def forward(self, images, proprio):
        # RGB uint8 [B,8,H,W,3] -> learned per-image spatial features.
        b,t,h,w,c = images.shape
        if (t,h,w,c) != (WINDOW,IMAGE_SIZE,IMAGE_SIZE,3) or proprio.shape != (b,WINDOW,34):
            raise ValueError("expected 8 RGB128 images and 8x34 robot/previous-action values")
        rgb = images.reshape(b*t,h,w,c).permute(0,3,1,2).float()/255.
        visual = self.cnn(rgb).reshape(b,t,128)
        robot = ((proprio-self.mean)/self.scale).clamp(-10,10)
        features = self.fuse(torch.cat([visual,robot],dim=-1)) + self.pos
        return self.out(self.encoder(features)[:,-1])


def load_visual_policy(path, device="cpu"):
    saved = torch.load(path,map_location=device,weights_only=True)
    if saved.get("version") != VERSION:
        raise ValueError("incompatible visual checkpoint")
    model = VisualReleasePolicy().to(device).eval()
    model.load_state_dict(saved["model"])

    @torch.inference_mode()
    def predict(features):
        images = torch.as_tensor(features["images"],device=device).unsqueeze(0)
        proprio = torch.as_tensor(features["proprio"],device=device).unsqueeze(0)
        return model(images,proprio)[0].cpu().numpy().clip(-1,1)

    return model,predict,saved
