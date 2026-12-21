"""The final table, on test windows that no count, solve or design choice has seen."""
import json
import os

import numpy as np
import torch

from data import ROOT, V, load, words
from model import HEADS, HIDDEN, LM, loss_on
from ngram import KN, flatten

train, dev, test = load()
table = {}


def add(name, per_split):
    table[name] = dict(dev=round(per_split(dev), 4), test=round(per_split(test), 4))
    print(f"{name:40s} dev {table[name]['dev']:.4f}  test {table[name]['test']:.4f}", flush=True)


counts = np.bincount(train, minlength=V) + 0.5
add("unigram", lambda w: float(-np.log(counts / counts.sum())[w[:, 1:]].mean()))
for order, name in ((2, "bigram table"), (3, "trigram table"), (4, "4-gram table")):
    m = KN(train, order, 0.8 if order == 2 else 0.9)  # discounts chosen on dev
    add(name, lambda w: float(-np.log(m.prob(*flatten(w, order - 1))).mean()))
for name in ("hand", "random", "hand_lr1e-3", "hand_lr3e-4", "tokens", "shuffled", "random_lr2e-3", "random_lr3e-4",
             "hand_big100_lr1e-3", "wide_hand_1", "wide_hand_2", "wide_random_1", "wide_random_2", "wide_random_lr3e-4",
             "wide_random_lr3e-4_seed2", "wide_random_lr3e-4_seed3"):
    path = f"{ROOT}/results/{name}.pt"
    if os.path.exists(path) and (name in ("hand", "random") or os.path.exists(f"{ROOT}/results/train_{name}.json")):
        model = (LM(2 * HEADS, 2 * HIDDEN) if name.startswith("wide") else LM()).to("mps")
        model.load_state_dict(torch.load(path, map_location="mps"))
        add(name, lambda w: loss_on(model, w))
        if name in ("hand", "random"):
            vocab, ids = words(), torch.tensor(dev[7:10, :12], device="mps")
            torch.manual_seed(0)
            with torch.no_grad():
                for _ in range(30):
                    z = model(ids)[:, -1]
                    z[:, V - 1] = -1e9
                    z = z.masked_fill(z < z.topk(20).values[:, -1:], -1e9)
                    ids = torch.cat([ids, torch.multinomial((z / 0.8).softmax(-1), 1)], 1)
            for row in ids.tolist():
                print("   ", repr("".join(vocab[i] for i in row[:12])), "->", repr("".join(vocab[i] for i in row[12:])))
json.dump(table, open(f"{ROOT}/results/final_test.json", "w"), indent=1)
