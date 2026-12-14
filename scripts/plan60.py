"""Compare one-step and five-step imitation with receding-horizon execution."""
import hashlib
import multiprocessing as mp
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from whole58 import WholeFrame, WholeHistory256, load256, read, save, st, rollout
from whole_frame_data import Demonstrations, data_directory
from report53 import verify, paired

HORIZON = 5
MODES = ("original", "single", "plan")


def targets(actions):
    indices = np.arange(len(actions))[:, None] + np.arange(HORIZON)
    valid = indices < len(actions)
    return actions[np.minimum(indices, len(actions) - 1)], valid


def plan_loss(prediction, action, valid, horizon):
    weights = prediction.new_tensor([1., .8, .64, .512, .4096])
    weights = weights * valid * (torch.arange(HORIZON, device=valid.device) < horizon)
    translation = F.smooth_l1_loss(prediction[..., :3], action[..., :3], reduction="none", beta=.1).mean(-1)
    grip = F.binary_cross_entropy_with_logits(prediction[..., 3], (action[..., 3] > 0).float(), reduction="none")
    return (((translation + .2 * grip) * weights).sum(-1) / weights.sum(-1)).mean()


def base(root, device):
    checkpoint = torch.load(root / "whole58/direct.pt", map_location="cpu", weights_only=True)
    model = WholeFrame(256)
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


class Planner(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.hidden = model.out[:2]
        last = model.out[-1]
        self.action = nn.Linear(last.in_features, HORIZON * 4)
        with torch.no_grad():
            self.action.weight.copy_(last.weight.repeat(HORIZON, 1))
            self.action.bias.copy_(last.bias.repeat(HORIZON))

    def forward(self, tokens):
        current = self.encoder(tokens)[:, -1]
        return self.action(self.hidden(current)).reshape(-1, HORIZON, 4)


def train(root, out):
    out.mkdir(parents=True, exist_ok=False)
    device = "cuda"
    model = base(root, device).eval()
    data = Demonstrations(data_directory(root))
    assert set(data.names) == set(read(root / "whole58/training.json")["keys"])
    features, plans, masks = [], [], []
    with torch.no_grad():
        for i in range(len(data.paths)):
            rgb, h, y = data.sequence(i)
            rgb = torch.from_numpy(rgb).to(device)
            state = torch.from_numpy(h).to(device)
            embedded = model.rgb((rgb.float() / 255. - model.background).flatten(1))
            indices = torch.arange(len(y), device=device)[:, None] + torch.arange(8, device=device)
            tokens = embedded[indices] + model.robot(((state-model.mean)/model.scale).clamp(-10,10)) + model.time
            actions, valid = targets(y)
            features.append(tokens); plans.append(actions); masks.append(valid)
    x = torch.cat(features)
    y = torch.from_numpy(np.concatenate(plans)).to(device)
    mask = torch.from_numpy(np.concatenate(masks)).to(device)
    assert len(x) == 3083 and int(mask.all(1).sum()) == 2159
    digest = hashlib.sha256((root/"whole58/direct.pt").read_bytes()).hexdigest()
    for mode, horizon in (("single",1), ("plan",5)):
        torch.manual_seed(60)
        agent = Planner(base(root,"cpu")).to(device).train()
        opt = torch.optim.AdamW(agent.parameters(), lr=2e-5)
        curve = []
        for epoch in range(12):
            total = 0.
            for batch in torch.randperm(len(y),device=device).split(64):
                opt.zero_grad(set_to_none=True)
                loss = plan_loss(agent(x[batch]),y[batch],mask[batch],horizon)
                if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(),1)
                opt.step()
                total += loss.item()*len(batch)
            curve.append(total/len(y))
        torch.save(dict(model=agent.state_dict(),base_sha256=digest,horizon=horizon),out/(mode+".pt"))
        save(out/(mode+"_training.json"),dict(windows=len(x),full_windows=2159,curve=curve,keys=data.names))
        print(mode,curve[-1],flush=True)


@lru_cache(None)
def predictor(root,out,mode):
    torch.set_num_threads(1)
    if mode == "original":return load256(root/"whole58/direct.pt")
    model = base(root,"cpu").eval()
    ck = torch.load(out/(mode+".pt"),map_location="cpu",weights_only=True)
    assert hashlib.sha256((root/"whole58/direct.pt").read_bytes()).hexdigest() == ck["base_sha256"]
    agent = Planner(model);agent.load_state_dict(ck["model"]);agent.eval()
    @torch.inference_mode()
    def run(f):
        tokens = model.tokens(torch.from_numpy(f["images"])[None],torch.from_numpy(f["proprio"])[None])
        action = agent(tokens)[0,0].numpy().copy()
        action[3] = 1 if action[3]>=0 else -1
        return action.clip(-1,1)
    return run


def evaluate(job):
    root,out,mode,g = job
    test = root/"fresh60";p=test/"test"/str(g);cases=read(p/"cases.json")
    folder=out/("actions_"+mode);folder.mkdir(exist_ok=True)
    run=predictor(root,out,mode);rows=[]
    for c in read(test/"frozen.json"):
        if c["group"] != g:continue
        k=c["id"]
        metrics,_=rollout(st.base,p,cases[k],run,opening=10,record_path=folder/f"fresh_{g}_{k}.npz",sensor_cls=WholeHistory256)
        rows.append(dict(split="fresh",**c,**metrics))
    save(out/f"{mode}_{g}.json",rows)
    return mode,g,len(rows),sum(r["caught"] for r in rows)


def report(root,out):
    frozen = read(root/"fresh60/frozen.json")
    groups = read(root/"fresh60/plan.json")["ids"]
    summary={};all_rows={}
    for mode in MODES:
        cases=sum([read(out/f"{mode}_{g}.json") for g in groups],[])
        assert [{k:r[k] for k in ("group","id","grams")} for r in cases] == frozen
        verify(out,mode,cases)
        all_rows[mode]=cases
        summary[mode]={str(g):dict(n=len(rows),caught=sum(r["caught"] for r in rows),
            bilateral=sum(r["peak_bilateral_ms"]>0 for r in rows))
            for g in (0,50,80) for rows in [[r for r in cases if not g or r["grams"]==g]]}
    summary["single_vs_plan"]=paired(all_rows["single"],all_rows["plan"])
    save(out/"summary.json",summary);print(summary)


if __name__ == "__main__":
    root,out=map(Path,sys.argv[1:3]);action=sys.argv[3];torch.set_num_threads(2)
    if action=="train":train(root,out)
    elif action=="eval":
        groups=read(root/"fresh60/plan.json")["ids"]
        assert read(root/"fresh60/frozen.json")
        with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
            for row in pool.imap_unordered(evaluate,[(root,out,m,g) for m in MODES for g in groups]):
                print(row,flush=True)
        report(root,out)
    else:report(root,out)
