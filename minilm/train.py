"""Ordinary gradient training, from random weights or from a checkpoint (the hand-written model).

    python minilm/train.py --name random
    python minilm/train.py --name hand --init results/hand.pt
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import ROOT, T, V, load
from model import HEADS, HIDDEN, LM, loss_on, place_inside

a = argparse.ArgumentParser()
a.add_argument("--name", required=True)
a.add_argument("--init")
a.add_argument("--part", choices=["all", "tokens", "shuffled"], default="all")
a.add_argument("--wide", action="store_true", help="twice the heads and neurons")
a.add_argument("--seed", type=int, default=1)
a.add_argument("--steps", type=int, default=5000)
a.add_argument("--lr", type=float, default=1e-3)
a.add_argument("--tokens", type=int, help="train on only the first so many tokens")
a.add_argument("--skip", type=int, default=0, help="leave out the first so many training tokens")
a.add_argument("--drop", type=float, default=0.0, help="dropout on what each block adds")
a.add_argument("--every", type=int, help="also check dev every so many steps")
a.add_argument("--warmup", type=int, default=200)
a = a.parse_args()

train, dev, _ = load(a.tokens, a.skip)
train = torch.from_numpy(train)
torch.manual_seed(a.seed)
model = (LM(2 * HEADS, 2 * HIDDEN) if a.wide else LM()).to("mps")
if a.init:
    written = torch.load(a.init, map_location="mps")
    # The written model keeps a gain of 17.7 in each RMSNorm, which multiplies every update. Move that gain into the
    # matrices that read the norm: same function, ordinary scale.
    for key in [k for k in written if k.endswith("norm1.weight") or k.endswith("norm2.weight") or k == "norm.weight"]:
        block = key.rsplit(".", 2)[0]
        readers = dict(norm1=["q", "k", "v"], norm2=["up", "gate"]).get(key.split(".")[-2])
        for name in [f"{block}.{r}.weight" for r in readers] if readers else ["unembed.weight"]:
            written[name] = written[name] * written[key]
        written[key] = torch.ones_like(written[key])
    if a.part == "tokens":  # only the embedding and output matrix; the blocks stay random
        written = {k: v for k, v in written.items() if not k.startswith("blocks") or "norm" in k}
    if a.part == "shuffled":  # same values in every tensor, random places
        written = {k: v.flatten()[torch.randperm(v.numel()).to(v.device)].view_as(v) for k, v in written.items()}
    if a.wide:
        place_inside(model, written)
    else:
        model.load_state_dict(written, strict=False)
decay = [p for p in model.parameters() if p.dim() == 2]
rest = [p for p in model.parameters() if p.dim() != 2]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=rest, weight_decay=0.0)], lr=a.lr)
draw = torch.Generator().manual_seed(a.seed)
marks = {0, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, a.steps}
for block in model.blocks:
    block.drop = a.drop
curve, best, started = [], 9e9, time.time()
for step in range(a.steps + 1):
    if step in marks or (a.every and step % a.every == 0):
        model.eval()
        value = loss_on(model, dev)
        model.train()
        curve.append(dict(step=step, tokens=step * 32 * T, dev=value, seconds=round(time.time() - started)))
        print(a.name, curve[-1], flush=True)
        if value < best:
            best = value
            torch.save(model.state_dict(), f"{ROOT}/results/{a.name}.pt")
        json.dump(dict(args=vars(a), curve=curve), open(f"{ROOT}/results/train_{a.name}.json", "w"), indent=1)
    if step == a.steps:
        break
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    at = torch.randint(0, len(train) - T - 1, (32,), generator=draw)
    w = torch.stack([train[i:i + T + 1] for i in at.tolist()]).to("mps")
    loss = F.cross_entropy(model(w[:, :-1]).reshape(-1, V), w[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
