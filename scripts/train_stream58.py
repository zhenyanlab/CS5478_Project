"""Train the 256 full-frame model from a disk-backed collection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from whole58 import WholeFrame
from whole_frame_data import Demonstrations, data_directory


def train(data_dir, output, epochs):
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    data = Demonstrations(data_dir)
    output.mkdir(parents=True, exist_ok=False)
    background, mean, scale = data.normalization()
    torch.manual_seed(57)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = WholeFrame(256).cuda()
    for dest, value in ((model.background, background), (model.mean, mean), (model.scale, scale)):
        dest.copy_(torch.from_numpy(value))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00015, fused=True)
    curve = []
    for epoch in range(epochs):
        total_loss = 0.
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for images, states, labels in data.batches(16, 57 + epoch):
            group_size = min(64, data.windows - (seen // 64) * 64)
            pred = model(torch.from_numpy(images).cuda(), torch.from_numpy(states).cuda())
            y = torch.from_numpy(labels).cuda()
            loss = F.smooth_l1_loss(pred[:, :3], y[:, :3], beta=.1)
            loss += .2 * F.binary_cross_entropy_with_logits(pred[:, 3], (y[:, 3] > 0).float())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            (loss * (len(y) / group_size)).backward()
            total_loss += loss.item() * len(y)
            seen += len(y)
            if seen % 64 == 0 or seen == data.windows:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        assert seen == data.windows
        curve.append(total_loss / seen)
        print(epoch + 1, seen, curve[-1], flush=True)
    temporary = output / "direct.partial.pt"
    torch.save(dict(version="whole58", model=model.state_dict()), temporary)
    temporary.replace(output / "direct.pt")
    manifest = dict(data=str(data_dir.resolve()), keys=data.names, windows=data.windows, epochs=epochs, curve=curve)
    (output / "training.json").write_text(json.dumps(manifest, indent=2))


def main(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    options = parser.parse_args(args)
    train(options.data_dir or data_directory(options.root), options.output, options.epochs)
