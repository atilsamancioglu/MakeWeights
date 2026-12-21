"""Is a model's knowledge in the distribution of its weights, or in where each weight sits?

Extends neuron-explorer's functional test (8 MLP layers of Qwen3.5-4B) to the whole network. Every "shuffle" moves the
stored BF16 values without changing them, so each tensor's histogram stays bit-for-bit identical.

Predictions, fixed before running:
  P1  neuron_relabel (hidden MLP neurons renamed consistently) costs nothing: almost all MLP entries move, function stays.
  P2  Shuffling all layers is no better than the unigram baseline, which knows only token frequencies.
  P3  rowcol_permute, which keeps the histogram AND all singular values, is no better than unigram either.
  P4  Damage grows with the share of entries shuffled; a few percent is survivable.

    python shuffle_test.py --text heldout.txt --chunks 64
"""
import argparse
import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

NAME = "Qwen/Qwen3.5-4B"
LENGTH = 129
PROMPT = "The capital of France is"


def load():
    cfg = AutoConfig.from_pretrained(NAME)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NAME)
    model = getattr(transformers, cfg.architectures[0]).from_pretrained(NAME, dtype=torch.bfloat16).to(dev).eval()
    layers = next(m for n, m in model.named_modules()
                  if isinstance(m, torch.nn.ModuleList) and n.endswith("language_model.layers"))
    return model, tok, layers, dev


def bits(p):
    return p.data.cpu().contiguous().view(torch.uint16).numpy().copy()


def write(p, array):
    p.data.copy_(torch.from_numpy(array).view(torch.bfloat16).to(p.device))


def shuffle(a, rng, share=1.0):
    flat = a.reshape(-1).copy()
    if share >= 1:
        rng.shuffle(flat)
    else:
        at = np.flatnonzero(rng.random(flat.size, dtype=np.float32) < share)
        flat[at] = flat[rng.permutation(at)]
    return flat.reshape(a.shape)


def rowcol(a, rng):
    """Independent row and column permutation: same histogram, same singular values, same entries per row."""
    if a.ndim != 2:
        return shuffle(a, rng)
    return a[rng.permutation(a.shape[0])][:, rng.permutation(a.shape[1])]


def gaussian(a, rng):
    x = torch.from_numpy(a).view(torch.bfloat16).float()
    fresh = torch.from_numpy(rng.standard_normal(a.shape, dtype=np.float32)) * x.std() + x.mean()
    return fresh.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--text", required=True)
    args.add_argument("--chunks", type=int, default=64)
    args.add_argument("--only", nargs="*")
    args.add_argument("--out", default="results/shuffle_test.json")
    args = args.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, tok, layers, dev = load()
    chunks, rest = [], []
    for doc in open(args.text).read().split("\n<<<DOC>>>\n"):
        ids = tok(doc, add_special_tokens=False).input_ids
        if len(chunks) < args.chunks:
            chunks += [ids[i:i + LENGTH] for i in range(0, len(ids) - LENGTH, LENGTH)]
        else:
            rest += ids  # other documents: the unigram baseline never sees the evaluation text
    data = torch.tensor(chunks[:args.chunks], device=dev)

    def nll():
        total = 0.0
        with torch.inference_mode():
            for i in range(0, len(data), 8):
                b = data[i:i + 8]
                logits = model(input_ids=b, use_cache=False).logits.float()
                total += float(torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), reduction="sum"))
        return total / data[:, 1:].numel()

    def sample():
        ids = tok(PROMPT, return_tensors="pt").input_ids.to(dev)
        with torch.inference_mode():
            for _ in range(12):
                step = model(input_ids=ids, use_cache=False).logits[:, -1].float().argmax(-1, keepdim=True)
                ids = torch.cat([ids, step], 1)
        return tok.decode(ids[0, -12:])

    vocab = model.get_input_embeddings().weight.shape[0]
    counts = np.bincount(rest, minlength=vocab) + 0.1
    unigram = float(-np.log(counts / counts.sum())[data[:, 1:].cpu().numpy()].mean())

    mlp, mixer = [], []  # mixer: full attention or gated linear attention, whichever the layer has
    for i, layer in enumerate(layers):
        for n, p in layer.named_parameters():
            if p.ndim >= 2:
                (mlp if n.startswith("mlp.") else mixer).append((i, n, p))
    blocks = mlp + mixer
    embedding = [(-1, "embedding", model.get_input_embeddings().weight)]
    order = np.random.default_rng(0).permutation(len(layers))
    first = lambda k: [t for t in blocks if t[0] in set(order[:k].tolist())]

    plan = {"base": ([], None)}
    plan["neuron_relabel"] = (mlp, "relabel")
    for k in (1, 2, 4, 8, 16):
        plan[f"shuffle_{k}_layers"] = (first(k), shuffle)
    plan["shuffle_mlp_all"] = (mlp, shuffle)
    plan["shuffle_attention_all"] = (mixer, shuffle)
    plan["shuffle_all_layers"] = (blocks, shuffle)
    plan["shuffle_all_layers_seed2"] = (blocks, shuffle)
    plan["rowcol_permute_all_layers"] = (blocks, rowcol)
    plan["gaussian_all_layers"] = (blocks, gaussian)
    for share in (0.01, 0.03, 0.1, 0.3):
        plan[f"shuffle_{share:.0%}_of_entries"] = (blocks, lambda a, r, s=share: shuffle(a, r, s))
    plan["shuffle_embedding_only"] = (embedding, shuffle)
    plan["shuffle_everything"] = (blocks + embedding, shuffle)
    plan["base_again"] = ([], None)

    report = dict(model=NAME, chunks=len(data), predicted_tokens=int(data[:, 1:].numel()),
                  matrices=dict(mlp=len(mlp), attention=len(mixer)),
                  weights=dict(blocks=sum(p.numel() for *_, p in blocks), embedding=embedding[0][2].numel()),
                  layer_order=order.tolist(), baselines=dict(uniform=float(np.log(vocab)), unigram=unigram),
                  unigram_tokens=len(rest), results={})
    print({k: v for k, v in report.items() if k != "layer_order"}, flush=True)

    for number, (name, (targets, how)) in enumerate(plan.items()):
        if args.only and name not in args.only:
            continue
        started, rng = time.time(), np.random.default_rng(1000 + number)
        saved, moved, total = [], 0, 0
        perms = {i: rng.permutation(layers[i].mlp.down_proj.in_features) for i in range(len(layers))}
        for i, n, p in targets:
            old = bits(p)
            if how == "relabel":
                new = old[:, perms[i]] if "down_proj" in n else old[perms[i]]
            else:
                new = how(old, rng)
            if how is not gaussian and p.numel() < 5e7:
                assert np.array_equal(np.bincount(old.reshape(-1), minlength=65536),
                                      np.bincount(new.reshape(-1), minlength=65536)), n
            moved, total = moved + int((old != new).sum()), total + old.size
            saved.append((p, old))
            write(p, new)
        loss = nll()
        row = dict(nll=loss, ppl=float(np.exp(loss)), changed=moved / total if total else 0.0, text=sample())
        for p, old in saved:
            write(p, old)
        row["seconds"] = round(time.time() - started)
        report["results"][name] = row
        json.dump(report, open(args.out, "w"), indent=1, ensure_ascii=False)
        print(f"{name:28s} nll {loss:7.3f}  ppl {row['ppl']:12.1f}  changed {row['changed']:.3f}  "
              f"{row['seconds']}s  {row['text']!r}", flush=True)


if __name__ == "__main__":
    main()
