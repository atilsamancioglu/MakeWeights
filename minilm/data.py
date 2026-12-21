"""Corpus for the mini LM: 7.4M training tokens, plus dev and test windows from documents never used for counting.

dev is for choosing scales and designs; test is only for the final table.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Only needed to rebuild data/corpus.npz: the runs/weight_patterns folder of the "Almost Gaussian" archive
# (doi:10.5281/zenodo.25478825), which holds the tokenised shards, the kept-token list and the held-out text.
SOURCE = os.environ.get("MAKEWEIGHTS_SOURCE", f"{ROOT}/source")
FILE = f"{ROOT}/data/corpus.npz"
V, T = 8000, 96  # id 7999 is "any other token"


def build():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    keep = np.load(f"{SOURCE}/tiny/keep.npy")
    remap = np.full(400_000, V - 1, dtype=np.int32)
    remap[keep] = np.arange(V - 1)
    docs = [remap[np.array(tok(d, add_special_tokens=False).input_ids)]
            for d in open(f"{SOURCE}/heldout.txt").read().split("\n<<<DOC>>>\n") if d.strip()]
    out = dict(train=np.concatenate([np.load(f"{SOURCE}/tiny/shard{i}.npy") for i in (0, 1)]).astype(np.int32),
               keep=keep)
    for name, part in (("dev", docs[::2]), ("test", docs[1::2])):
        windows = [d[i:i + T + 1] for d in part for i in range(0, len(d) - T, T + 1)]
        pick = np.random.default_rng(0).permutation(len(windows))[:2000]
        out[name] = np.stack([windows[i] for i in pick])
    np.savez(FILE, **out)


def load(tokens=None, skip=0):
    """Keep only `tokens` training tokens, after the first `skip` (the small-data tests). dev and test never change."""
    if not os.path.exists(FILE):
        build()
    z = np.load(FILE)
    return z["train"][skip:skip + tokens if tokens else None].astype(np.int64), z["dev"].astype(np.int64), z["test"].astype(np.int64)


def words():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    return [tok.decode([int(i)]) for i in np.load(FILE)["keep"]] + ["<?>"]
