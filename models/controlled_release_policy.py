"""Small continuous-action Transformer, randomly initialized (no base weights)."""
from __future__ import annotations

import numpy as np
import torch

from training.controlled_release import VERSION, WINDOW


class ReleasePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(46))
        self.register_buffer("scale", torch.ones(46))
        self.in_proj = torch.nn.Linear(46, 64)
        self.pos = torch.nn.Parameter(torch.zeros(WINDOW, 64))
        layer = torch.nn.TransformerEncoderLayer(64, 4, 128, dropout=0., batch_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = torch.nn.Linear(64, 3)

    def forward(self, x):
        x = torch.clamp((x-self.mean)/self.scale, -10., 10.)
        x = self.in_proj(x) + self.pos
        # The complete window is past/current state; there are no future tokens.
        return self.out(self.encoder(x)[:, -1])


def load_policy(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("version") != VERSION or saved.get("window") != WINDOW:
        raise ValueError("incompatible controlled-release checkpoint")
    model = ReleasePolicy().to(device)
    model.load_state_dict(saved["model"])
    model.eval()

    @torch.inference_mode()
    def predict(features):
        value = model(torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(0))
        return np.clip(value[0].cpu().numpy(), -1., 1.)

    return model, predict, saved
