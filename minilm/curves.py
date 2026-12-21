"""Compare the training race: dev loss by step, and how many training tokens each start needs to reach a given loss."""
import glob
import json
import os

from data import ROOT

runs = {os.path.basename(f)[6:-5]: {p["step"]: p["dev"] for p in json.load(open(f))["curve"]}
        for f in sorted(glob.glob(f"{ROOT}/results/train_*.json"))}
print("step   " + " ".join(f"{n:>13s}" for n in runs))
for s in next(iter(runs.values())):
    print(f"{s:5d}  " + " ".join(f"{r.get(s, float('nan')):13.3f}" for r in runs.values()))


def tokens_to(curve, level):
    points = sorted(curve.items())
    if points[0][1] <= level:
        return "0"
    for (a, x), (b, y) in zip(points, points[1:]):
        if x > level >= y:
            return f"{(a + (x - level) / (x - y) * (b - a)) * 32 * 96 / 1e6:.2f}M"
    return "-"


for level in (4.85, 4.8, 4.7, 4.6, 4.5, 4.4, 4.35):
    print(f"to {level:.2f}" + " ".join(f"{tokens_to(r, level):>13s}" for r in runs.values()))
