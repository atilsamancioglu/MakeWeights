"""Small-data tests: final table. Every count and every training step used only the first --tokens tokens.

    python minilm/small_test.py                                  # 1M tokens, results/small_test.json
    python minilm/small_test.py --tokens 2000000 --prefix split  # 2M tokens, results/split_test.json
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from data import ROOT, load
from model import HEADS, HIDDEN, LM, loss_on
from ngram import KN, flatten
from write_weights import sample_windows

a = argparse.ArgumentParser()
a.add_argument("--tokens", type=int, default=1_000_000)
a.add_argument("--prefix", default="small")
a = a.parse_args()
train, dev, test = load(a.tokens)
seen, table = sample_windows(train, 400, seed=9), {}
for order, d in ((2, 0.8), (3, 0.9), (4, 0.9)):  # discounts chosen on dev
    m = KN(train, order, d)
    row = {k: float(-np.log(m.prob(*flatten(w, order - 1))).mean()) for k, w in (("dev", dev), ("test", test))}
    table[f"{order}-gram table"] = row
for path in [f"{ROOT}/results/small_hand.pt"] + sorted(glob.glob(f"{ROOT}/results/{a.prefix}_*_*.pt")):
    name = os.path.basename(path)[:-3]
    state = torch.load(path, map_location="mps")
    model = LM(*((HEADS, HIDDEN) if len(state["blocks.0.up.bias"]) == HIDDEN else (2 * HEADS, 2 * HIDDEN))).to("mps").eval()
    model.load_state_dict(state)
    table[name] = dict(dev=loss_on(model, dev), test=loss_on(model, test), training_text=loss_on(model, seen))
    log = f"{ROOT}/results/train_{name}.json"
    if os.path.exists(log):
        curve = json.load(open(log))["curve"]
        table[name].update(best_step=min(curve, key=lambda p: p["dev"])["step"], last_dev=curve[-1]["dev"])
    del model
for name, row in table.items():
    print(f"{name:28s}", "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
json.dump(table, open(f"{ROOT}/results/{a.prefix}_test.json", "w"), indent=1)
