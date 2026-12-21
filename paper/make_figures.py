"""Figures for the paper, drawn only from results/*.json.

    uv run --no-project --with matplotlib python paper/make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, FIG = f"{HERE}/../results", f"{HERE}/figures"
BLUE, ORANGE, AQUA, GRAY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c9c9c9", "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "legend.frameon": False, "lines.linewidth": 1.6, "pdf.fonttype": 42, "axes.titlesize": 8.5})

# 1. the shuffle test
r = json.load(open(f"{RESULTS}/shuffle_test.json"))
rows = [("original model", "base"), ("hidden neurons relabelled", "neuron_relabel"), None,
        ("1% of entries shuffled", "shuffle_1%_of_entries"), ("3% of entries", "shuffle_3%_of_entries"),
        ("10% of entries", "shuffle_10%_of_entries"), ("30% of entries", "shuffle_30%_of_entries"), None,
        ("1 of 32 layers shuffled", "shuffle_1_layers"), ("2 layers", "shuffle_2_layers"),
        ("4 layers", "shuffle_4_layers"), ("8 layers", "shuffle_8_layers"), None,
        ("all layers shuffled", "shuffle_all_layers"), ("rows and columns permuted", "rowcol_permute_all_layers"),
        ("matched Gaussian", "gaussian_all_layers")]
fig, ax = plt.subplots(figsize=(6.3, 3.5))
y, ticks, names = 0, [], []
for row in rows:
    if row is None:
        y += 0.5
        continue
    v = r["results"][row[1]]["nll"]
    ax.barh(y, v, height=0.72, color=GRAY if row[1] in ("base", "neuron_relabel") else BLUE)
    ax.text(v + 0.15, y, f"{v:.2f}", va="center", fontsize=7.5, color=INK, zorder=3,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ticks.append(y), names.append(row[0])
    y += 1
for value, label in ((r["baselines"]["unigram"], "unigram"), (r["baselines"]["uniform"], "uniform")):
    ax.axvline(value, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.text(value, -0.75, f"{label} {value:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_yticks(ticks, names), ax.tick_params(axis="y", length=0), ax.set_ylim(y - 0.4, -0.7), ax.set_xlim(0, 15.9)
ax.set_xlabel("loss on held-out text (nats per token)")
fig.tight_layout(), fig.savefig(f"{FIG}/shuffle.pdf"), plt.close(fig)


# 2. the races
def curve(name):
    c = json.load(open(f"{RESULTS}/train_{name}.json"))["curve"]
    return [p["tokens"] / 1e6 for p in c], [p["dev"] for p in c]


big = json.load(open(f"{RESULTS}/final_test.json"))
small = json.load(open(f"{RESULTS}/small_test.json"))
split = json.load(open(f"{RESULTS}/split_test.json"))
panels = [
    ("(a) 7.4M tokens, written circuits alone", big["4-gram table"]["dev"], (4.2, 5.45), [
        ("random", ORANGE, "-", ["random"]), ("written", BLUE, "-", ["hand_big100_lr1e-3"]),
        ("embedding and output only", AQUA, "-", ["tokens"])]),
    ("(b) 7.4M tokens, with open capacity", big["4-gram table"]["dev"], (4.2, 5.45), [
        ("random", ORANGE, "-", ["wide_random_lr3e-4", "wide_random_lr3e-4_seed2", "wide_random_lr3e-4_seed3"]),
        ("written", BLUE, "-", ["wide_hand_1", "wide_hand_2"])]),
    ("(c) 1M tokens, counted and trained on", small["3-gram table"]["dev"], (4.8, 5.65), [
        ("random", ORANGE, "-", ["small_random_d0.2_lr3e-4", "small_random_seed2"]),
        ("written", BLUE, "-", ["small_hand_d0.2_lr3e-4", "small_hand_seed2"]),
        ("embedding and output only", AQUA, "-", ["small_tokens"])]),
    ("(d) 2M tokens, written from one half", split["3-gram table"]["dev"], (4.55, 5.45), [
        ("random", ORANGE, "-", ["split_random_d0", "split_random_d0_seed2"]),
        ("written, trained on other half", BLUE, "-", ["split_hand_d0.2", "split_hand_d0.2_seed2"]),
        ("written, no split", BLUE, (0, (4, 2)), ["split_both_d0.2"])])]
fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
for ax, (title, bar, limits, series) in zip(axes.flat, panels):
    ax.axhline(bar, color=GRAY, lw=0.9, ls=(0, (1, 1.5)))
    for label, colour, style, names in series:
        for i, name in enumerate(names):
            ax.plot(*curve(name), color=colour, ls=style, lw=1.6 if i == 0 else 1.0, label=label if i == 0 else None)
    ax.set_title(title, loc="left", color=INK), ax.set_ylim(*limits), ax.set_xlim(0, None)
    ax.legend(fontsize=7.5, loc="upper right", handlelength=1.8)
    low = title.startswith("(c)")  # keep the label clear of the curve just above the line
    ax.text(ax.get_xlim()[1], bar, "best n-gram table", fontsize=7, color=SOFT, ha="right", va="top" if low else "bottom")
for ax in axes[1]:
    ax.set_xlabel("training tokens processed (millions)")
for ax in axes[:, 0]:
    ax.set_ylabel("development loss (nats)")
fig.tight_layout(), fig.savefig(f"{FIG}/races.pdf"), plt.close(fig)
