"""Small-data test: loss on the 1M training tokens themselves against loss on unseen text."""
import os

import torch

from data import ROOT, load
from model import HEADS, HIDDEN, LM, loss_on
from write_weights import sample_windows

train, dev, _ = load(1_000_000)
seen, unseen = sample_windows(train, 400, seed=9), dev[:400]
for name in ("small_hand", "small_hand_d0.2_lr3e-4", "small_random_d0.2_lr3e-4"):
    if os.path.exists(f"{ROOT}/results/{name}.pt"):
        model = (LM() if name == "small_hand" else LM(2 * HEADS, 2 * HIDDEN)).to("mps").eval()
        model.load_state_dict(torch.load(f"{ROOT}/results/{name}.pt", map_location="mps"))
        s, u = loss_on(model, seen), loss_on(model, unseen)
        print(f"{name:28s} training text {s:.3f}  unseen text {u:.3f}  gap {u - s:.3f}", flush=True)
