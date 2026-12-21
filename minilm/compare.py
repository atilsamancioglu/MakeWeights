"""Numbers quoted in the paper for the full-text race: test loss per seed, paired differences, tokens to reach a loss."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from data import ROOT, V, load
from model import HEADS, HIDDEN, LM

HAND = ["wide_hand_1", "wide_hand_2"]
RANDOM = ["wide_random_lr3e-4", "wide_random_lr3e-4_seed2", "wide_random_lr3e-4_seed3"]
_, _, test = load()


def per_window(name):
    model = LM(2 * HEADS, 2 * HIDDEN).to("mps").eval()
    model.load_state_dict(torch.load(f"{ROOT}/results/{name}.pt", map_location="mps"))
    out = []
    with torch.no_grad():
        for i in range(0, len(test), 50):
            w = torch.from_numpy(test[i:i + 50]).to("mps")
            out.append(F.cross_entropy(model(w[:, :-1]).reshape(-1, V), w[:, 1:].reshape(-1), reduction="none")
                       .view(len(w), -1).mean(1).cpu())
    return torch.cat(out).numpy()


loss = {n: per_window(n) for n in HAND + RANDOM}
for n, x in loss.items():
    print(f"{n:28s} test {x.mean():.4f}")
d = np.mean([loss[n] for n in RANDOM], 0) - np.mean([loss[n] for n in HAND], 0)
print(f"random minus written, averaged over seeds: {d.mean():.4f} +- {1.96 * d.std() / len(d) ** .5:.4f} (95%, over windows)")


def tokens_to(name, level):
    q = [(p["tokens"] / 1e6, p["dev"]) for p in json.load(open(f"{ROOT}/results/train_{name}.json"))["curve"]]
    return next((round(a + (x - level) / (x - y) * (b - a), 2) for (a, x), (b, y) in zip(q, q[1:]) if x > level >= y), None)


for level in (4.7, 4.6, 4.5, 4.4, 4.35, 4.33):
    print(f"million tokens to {level}", {n: tokens_to(n, level) for n in HAND + RANDOM})
