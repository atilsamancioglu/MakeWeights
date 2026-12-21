"""Write the transformer's weights without backprop: no loss gradient through the network, no optimizer.

Everything comes from counting the training text and from closed-form least-squares solves on those counts.

The 512 numbers at each position (the residual stream):
  OUT    448 output coordinates. Whatever is written here is multiplied by the output matrix to give word scores, so
         every part of the network simply adds "what is still missing" in these coordinates.
  CONST  a large constant that makes RMSNorm nearly linear
  RARE   log weight of the token, so averaging heads can prefer informative words
  CODE   a random identity code of the current token
  PCODE  the identity code of the previous token, put there by a head in block 1

    python minilm/write_weights.py            # writes results/hand.pt
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from data import ROOT, T, V, load
from factor import factor
from model import D, HEADS, HIDDEN, LM, loss_on

OUT, CONST, RARE, CODE, PCODE = slice(0, 448), 448, 449, slice(450, 481), slice(481, 512)
W = D // HEADS
DEV = "mps"
OFF = -40.0
BIG = 400.0  # size of CONST; RMSNorm then divides everything by BIG / sqrt(D)
UNIT = BIG / math.sqrt(D)


class Counts:
    """Kneser-Ney trigram table held so that whole rows p(. | a, b) can be read on the GPU."""

    def __init__(self, train, d=0.9):
        self.uni = torch.from_numpy(np.bincount(train, minlength=V) + 0.5).float()
        self.uni /= self.uni.sum()
        pair = torch.from_numpy(np.bincount(train[:-1] * V + train[1:], minlength=V * V).reshape(V, V)).float()
        skip = torch.from_numpy(np.bincount(train[:-2] * V + train[2:], minlength=V * V).reshape(V, V)).float()
        key = (train[:-2] * V + train[1:-1]) * V + train[2:]
        key, count = np.unique(key, return_counts=True)
        kinds = torch.from_numpy(np.bincount(key % (V * V), minlength=V * V).reshape(V, V)).float()
        self.pair = pair
        base = (pair > 0).sum(0).float() + 0.5
        base /= base.sum()
        self.bigram = self.smooth(pair, base, 0.8)        # p(y | b) from occurrences
        self.lower = self.smooth(kinds, base, 0.8)        # p(y | b) as the trigram's fallback
        self.skip = self.smooth(skip, base, 0.8)          # p(y | a), one token in between
        self.freq = (pair.sum(1) + 0.5) / (pair.sum() + 0.5 * V)
        ctx, start, size = np.unique(key // V, return_index=True, return_counts=True)
        total = np.add.reduceat(count, start)
        self.ctx, self.start, self.size, self.total = ctx, start, size, total
        self.next, self.d = key % V, d
        self.value = (np.maximum(count - d, 0) / np.repeat(total, size)).astype(np.float32)
        self.gpu = self.lower.to(DEV)

    @staticmethod
    def smooth(c, base, d):
        n = c.sum(1, keepdim=True)
        never = n == 0  # a word that the text never continues: fall back to the base rates
        n = n.clamp(min=1)
        p = (c - d).clamp(min=0) / n + torch.where(never, 1.0, d * (c > 0).sum(1, keepdim=True) / n) * base
        return p / p.sum(1, keepdim=True)

    def trigram(self, a, b):
        """Dense [N, V] probabilities for N contexts (a then b)."""
        q = a * V + b
        at = np.minimum(np.searchsorted(self.ctx, q), len(self.ctx) - 1)
        hit = self.ctx[at] == q
        size = np.where(hit, self.size[at], 0)
        keep = np.where(hit, self.d * self.size[at] / self.total[at], 1.0).astype(np.float32)
        p = self.gpu[torch.from_numpy(b).to(DEV)] * torch.from_numpy(keep).to(DEV)[:, None]
        row = np.repeat(np.arange(len(q)), size)
        col = np.repeat(self.start[at] - np.concatenate([[0], np.cumsum(size)[:-1]]), size) + np.arange(size.sum())
        p.index_put_((torch.from_numpy(row).to(DEV), torch.from_numpy(self.next[col]).to(DEV)),
                     torch.from_numpy(self.value[col]).to(DEV), accumulate=True)
        return p


def teacher(counts, windows, cache=0.08, induction=0.15):
    """Count-based next-token probabilities: trigram, plus tokens seen in this window, plus what followed x_t before."""
    X = windows[:, :-1]
    prev = np.concatenate([X[:, :1], X[:, :-1]], 1)
    p = counts.trigram(prev.reshape(-1), X.reshape(-1))
    x = torch.from_numpy(X).to(DEV)
    B = len(x)
    back = torch.arange(T, device=DEV)[:, None] - torch.arange(T, device=DEV)[None]
    real = (x != V - 1)[:, None, :]
    match = ((x[:, :, None] == x[:, None, :]) & (back > 0) & real).float()
    weight = match / match.sum(-1, keepdim=True).clamp(min=1)
    after = torch.cat([x[:, 1:], x[:, -1:]], 1)  # s < t, so x_{s+1} is always visible
    row = torch.arange(B * T, device=DEV).view(B, T, 1).expand(B, T, T)
    ind = torch.zeros(B * T, V, device=DEV).index_put_(
        (row.reshape(-1), after[:, None, :].expand(B, T, T).reshape(-1)), weight.reshape(-1), accumulate=True)
    has = (match.sum(-1) > 0).float().reshape(-1, 1) * induction
    p = (1 - has) * p + has * ind
    w = (torch.exp(-back / 40) * (back >= 0) * real).float()
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
    seen = torch.zeros(B * T, V, device=DEV).index_put_(
        (row.reshape(-1), x[:, None, :].expand(B, T, T).reshape(-1)), w.reshape(-1), accumulate=True)
    return (1 - cache) * p + cache * seen


def sample_windows(train, n, seed=0):
    at = np.random.default_rng(seed).integers(0, len(train) - T - 1, n)
    return train[at[:, None] + np.arange(T + 1)]


def blank(model):
    for p in model.parameters():
        p.data.zero_()
    for m in model.modules():
        if isinstance(m, torch.nn.RMSNorm):
            m.weight.data.fill_(UNIT)  # undo the division, so every block reads the residual stream as it was written


def write_tokens(model, counts, rarity=0.5, tokens=None):
    path = f"{ROOT}/data/factor448{f'_{tokens}' if tokens else ''}.pt"  # never reuse counts from more text
    if not os.path.exists(path):
        E, U, b = factor(counts.bigram, counts.freq, counts.uni.log(), 448)
        torch.save([t.cpu() for t in (E, U, b)], path)
    E, U, b = (t.to(DEV) for t in torch.load(path))
    e = model.embed.weight.data
    e[:, OUT], e[:, CONST] = E, BIG
    e[:, RARE] = (-rarity * counts.uni.log()).clamp(max=6.0).to(DEV)
    e[V - 1, RARE] = -10.0
    code = torch.randn(V, 31, generator=torch.Generator().manual_seed(0))
    e[:, CODE] = (code / code.norm(dim=1, keepdim=True)).to(DEV)
    e[V - 1, CODE] = 0.0  # "any other token" is not one word, so it must never match itself
    model.unembed.weight.data[:, OUT], model.unembed.bias.data = U, b


def pattern(block, head, kind):
    """Set where a head looks. Content enters only through RARE and the identity codes."""
    q, k, dist = block.q.weight.data, block.k.weight.data, block.distance.data
    steps = torch.arange(T, device=DEV).float()
    at = torch.arange(31, device=DEV)
    if kind[0] == "back":                      # exactly n tokens back
        dist[head] = OFF
        dist[head, kind[1]] = 0.0
        dist[head, 0] = max(float(dist[head, 0]), OFF / 2)
    elif kind[0] == "recent":                  # informative words, fading with distance
        dist[head] = -steps / kind[1]
        q[head * W, CONST] = 8.0 / BIG
        k[head * W, RARE] = 1.0                # score = 8 * 1 * RARE / sqrt(64) = RARE
    elif kind[0] == "induction":               # the place right after the latest copy of the current token
        dist[head] = -steps / kind[1]
        dist[head, 0] = kind[2]                # no earlier copy: look at itself (a true match scores 288)
        q[head * W + at, CODE.start + at] = 48.0
        k[head * W + at, PCODE.start + at] = 48.0


def weights_of(block, head, x):
    """Attention weights [B, T, T] of one head for residual input x."""
    h = block.norm1(x)
    q = block.q(h)[..., head * W:(head + 1) * W]
    k = block.k(h)[..., head * W:(head + 1) * W]
    back = torch.arange(T, device=DEV)[:, None] - torch.arange(T, device=DEV)[None]
    s = q @ k.transpose(1, 2) / math.sqrt(W) + block.distance[head][back.clamp(min=0)]
    return s.masked_fill(back < 0, float("-inf")).softmax(-1)


def errors(U, b, r, target, chunk=2000):
    """Word-score errors log p - log q, weighted by (p + q) / 2, projected onto the output coordinates.

    Returns the pull on each context and the average curvature, i.e. both sides of a least-squares problem.
    """
    pull, H = torch.zeros_like(r), torch.zeros(r.shape[1], r.shape[1], device=DEV)
    for i in range(0, len(r), chunk):
        logq = (r[i:i + chunk] @ U.T + b).log_softmax(1)
        p = target[i:i + chunk].float().clamp(min=1e-9)
        w = (p + logq.exp()) / 2
        e = w * (p.log() - logq)
        m, total = w @ U, w.sum(1, keepdim=True)
        pull[i:i + chunk] = e @ U - m * e.sum(1, keepdim=True) / total
        H += (U.T * w.sum(0)) @ U - (m / total).T @ m
    return pull, H / len(r)


def missing(U, b, r, target, top=800, ridge=0.05, chunk=400):
    """For each single context, the change to its output coordinates that moves its word scores to the counted ones."""
    out, eye = torch.zeros_like(r), torch.eye(r.shape[1]) * ridge
    for i in range(0, len(r), chunk):
        logq = (r[i:i + chunk] @ U.T + b).log_softmax(1)
        p = target[i:i + chunk].float().clamp(min=1e-9)
        w, at = ((p + logq.exp()) / 2).topk(top, dim=1)
        e, u, total = (p.log() - logq).gather(1, at), U[at], w.sum(1, keepdim=True)
        u, e = u - ((w[:, :, None] * u).sum(1) / total)[:, None], e - (w * e).sum(1, keepdim=True) / total
        wu = w[:, :, None] * u
        out[i:i + chunk] = torch.linalg.solve((wu.transpose(1, 2) @ u).cpu() + eye,
                                              (wu.transpose(1, 2) @ e[:, :, None]).cpu())[:, :, 0].to(DEV)
    return out


def neurons(block, reads, threshold, values, sharp=30.0):
    """One neuron per row of `values`: silent below `threshold`, and adds exactly values[i] when its pattern is complete."""
    n, peak = len(values), reads["peak"]
    gate = block.gate.weight.data
    for where, vectors in reads["patterns"]:
        gate[:n, where] += sharp * vectors
    block.gate.bias.data[:n] = -sharp * threshold
    block.up.bias.data[:n] = 1.0
    top = torch.nn.functional.silu(torch.tensor(sharp * (peak - threshold)))
    block.down.weight.data[OUT, :n] = (values / top).T


def copy_boosts(counts, windows, prior=20.0):
    """How much to raise word c after "x c ... x", so that its average probability equals how often c really follows.

    Pure counting on training windows. The window's own occurrences are removed from the bigram counts first.
    """
    X, Y = torch.from_numpy(windows[:, :-1]).to(DEV), torch.from_numpy(windows[:, 1:]).to(DEV)
    back = torch.arange(T, device=DEV)[:, None] - torch.arange(T, device=DEV)[None]
    same = (X[:, :, None] == X[:, None, :]) & (back > 0) & (X != V - 1)[:, None, :]
    last = torch.where(same, torch.arange(T, device=DEV), -1).amax(-1)
    i, t = (last >= 0).nonzero(as_tuple=True)
    c = X[i, last[i, t] + 1]
    hit = (Y[i, t] == c).float()
    inside = (same[i, t] & (torch.cat([X[:, 1:], X[:, -1:]], 1)[i] == c[:, None])).sum(1) + hit
    pair = counts.pair.to(DEV)
    n = pair.sum(1)
    x = X[i, t]
    q = ((pair[x, c] - inside - 0.8).clamp(min=0) + 0.8 * 0.3 * n[x].sqrt() * counts.uni.to(DEV)[c]) / n[x].clamp(min=1)
    logit = torch.logit(q.clamp(1e-7, 0.999))

    def balance(group, size, extra_n=0.0, centre=0.0):
        lo, hi = torch.full((size,), -3.0, device=DEV), torch.full((size,), 12.0, device=DEV)
        want = torch.zeros(size, device=DEV).index_add_(0, group, hit)
        for _ in range(25):
            mid = (lo + hi) / 2
            got = torch.zeros(size, device=DEV).index_add_(0, group, torch.sigmoid(logit + mid[group]))
            high = got + extra_n * (mid - centre) * 0.1 > want
            lo, hi = torch.where(high, lo, mid), torch.where(high, mid, hi)
        return (lo + hi) / 2

    overall = balance(torch.zeros_like(c), 1)
    boost = balance(c, V, extra_n=prior, centre=overall)
    return boost, float(overall), float(hit.mean()), torch.bincount(c, minlength=V)


class Writer:
    def __init__(self, model, counts, windows, per_window=48):
        self.m, self.counts, self.windows = model, counts, windows
        self.U, self.b = model.unembed.weight.data[:, OUT], model.unembed.bias.data
        g = torch.Generator().manual_seed(1)
        self.at = torch.stack([torch.randperm(T, generator=g)[:per_window] for _ in windows]).to(DEV)
        self.row = torch.arange(len(windows), device=DEV)[:, None]
        target = []
        for i in range(0, len(windows), 50):
            p = teacher(counts, windows[i:i + 50]).view(-1, T, V)
            target.append(p[torch.arange(len(p), device=DEV)[:, None], self.at[i:i + 50]].reshape(-1, V).half())
        self.target = torch.cat(target)
        self.x = model.embed(torch.from_numpy(windows[:, :-1]).to(DEV))
        self.used = np.zeros(0, dtype=np.int64)  # word pairs that already have a neuron
        self.fit = int(len(windows) * 0.85) * per_window  # the last 15% of windows only choose step sizes

    def here(self):
        return self.x[self.row, self.at].reshape(-1, D)[:, OUT]

    def score(self, r, target):
        return -sum(float((target[i:i + 2000].float() * (r[i:i + 2000] @ self.U.T + self.b).log_softmax(1)).sum())
                    for i in range(0, len(r), 2000)) / len(r)

    def step_size(self, delta, grid=(0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
        r, t = self.here()[self.fit:], self.target[self.fit:]
        scores = {g: self.score(r + g * delta[self.fit:], t) for g in grid}
        best = min(scores, key=scores.get)
        self.note = f"step {best}, held-out counts {self.score(r, t):.3f} -> {scores[best]:.3f}"
        return best

    def solve(self, Z, ridge, damp):
        """The linear map from sources Z to output coordinates that best removes the current errors."""
        pull, H = errors(self.U, self.b, self.here()[:self.fit], self.target[:self.fit])
        z = Z[:self.fit]
        G = (z.T @ z / len(z)).cpu().double()
        G += ridge * torch.diag(G.diagonal() + 1e-3 * G.diagonal().mean())
        H = H.cpu().double()
        H += damp * H.diagonal().mean() * torch.eye(len(H)).double()
        A = torch.linalg.solve(G, (z.T @ pull / len(z)).cpu().double())
        return torch.linalg.solve(H, A.T).T, G, H

    def attention(self, layer, plan, ridge=0.1, damp=1.0):
        """plan: [(pattern, number of heads)]. Patterns are set by hand; one joint solve decides what they pass on."""
        block, head, sources, heads = self.m.blocks[layer], 0, [], []
        for kind, n in plan:
            if kind[0] == "skip":  # heads already written by hand
                head += n
                continue
            if kind[0] == "code":  # plain wiring: carry the previous token's identity
                pattern(block, head, ("back", 1))
                i = torch.arange(31, device=DEV)
                block.v.weight.data[head * W + i, CODE.start + i] = 1.0
                block.o.weight.data[PCODE.start + i, head * W + i] = 1.0
                head += 1
                continue
            for j in range(n):
                pattern(block, head + j, kind)
            seen = torch.cat([weights_of(block, head, self.x[i:i + 200]) @ self.x[i:i + 200][..., OUT]
                              for i in range(0, len(self.x), 200)])
            sources.append(seen[self.row, self.at].reshape(-1, 448))
            heads.append(range(head, head + n))
            head += n
        Z = torch.cat(sources, 1)
        A, G, H = self.solve(Z, ridge, damp)
        R = torch.linalg.cholesky(H)
        delta, parts = 0, []
        for j, hs in enumerate(heads):  # split each source's map over its heads: 64 channels each, most useful first
            mine = slice(j * 448, (j + 1) * 448)
            L = torch.linalg.cholesky(G[mine, mine])
            u, s, vt = torch.linalg.svd(L.T @ A[mine] @ R, full_matrices=False)
            k = len(hs) * W
            root = s[:k].sqrt()
            read = (torch.linalg.solve_triangular(L.T, u[:, :k], upper=True) * root).float().to(DEV)
            write = torch.linalg.solve_triangular(R.T, (vt[:k] * root[:, None]).T, upper=True).T.float().to(DEV)
            parts.append((hs, read, write))
            delta = delta + Z[:, mine] @ read @ write
        g = self.step_size(delta)
        for hs, read, write in parts:
            for c, h in enumerate(hs):
                block.v.weight.data[h * W:(h + 1) * W, OUT] = read[:, c * W:(c + 1) * W].T
                block.o.weight.data[OUT, h * W:(h + 1) * W] = g * write[c * W:(c + 1) * W].T
        self.x = torch.cat([self.x[i:i + 200] + block.attend(self.x[i:i + 200]) for i in range(0, len(self.x), 200)])


    def settle_mlp(self, block):
        self.x = torch.cat([self.x[i:i + 200] + block.mlp(self.x[i:i + 200]) for i in range(0, len(self.x), 200)])

    def pair_neurons(self, layer, n=HIDDEN):
        """One neuron per word pair "a b": fires on exactly that pair and adds what the counts know beyond b alone."""
        c, block = self.counts, self.m.blocks[layer]
        a, b = c.ctx // V, c.ctx % V
        ok = np.flatnonzero((a != V - 1) & (b != V - 1) & ~np.isin(c.ctx, self.used))
        ok = ok[np.argsort(-c.total[ok])[:24000]]
        gain, states = [], []
        for i in range(0, len(ok), 2000):
            a_, b_ = a[ok[i:i + 2000]], b[ok[i:i + 2000]]
            x = self.m.embed(torch.from_numpy(np.stack([a_, b_], 1)).to(DEV))
            for earlier in range(layer):
                x = self.m.blocks[earlier](x)
            r = (x + block.attend(x))[:, 1, OUT]
            p = c.trigram(a_, b_).clamp(min=1e-9)
            kl = (p * (p.log() - (r @ self.U.T + self.b).log_softmax(1))).sum(1)
            gain.append(kl.cpu() * torch.from_numpy(c.total[ok[i:i + 2000]]))
            states.append(r)
        pick = torch.cat(gain).topk(n).indices
        chosen = ok[pick.numpy()]
        self.used = np.concatenate([self.used, c.ctx[chosen]])
        p = torch.cat([c.trigram(a[chosen[i:i + 1000]], b[chosen[i:i + 1000]]) for i in range(0, n, 1000)])
        values = missing(self.U, self.b, torch.cat(states)[pick.to(DEV)], p)
        code = self.m.embed.weight.data[:, CODE]
        neurons(block, dict(peak=2.0, patterns=[(CODE, code[torch.from_numpy(b[chosen]).to(DEV)]),
                                                (PCODE, code[torch.from_numpy(a[chosen]).to(DEV)])]), 1.7, values)
        self.note = f"pairs cover {c.total[chosen].sum() / c.total.sum():.1%} of text"
        self.settle_mlp(block)

    def copy_head(self, layer, tau, null):
        """Head 0 finds the latest earlier copy of the current word and fetches the identity of the word after it.
        Head 1 clears the slot that held the previous word's identity."""
        block, i = self.m.blocks[layer], torch.arange(31, device=DEV)
        pattern(block, 0, ("induction", tau, null))
        pattern(block, 1, ("back", 0))
        block.v.weight.data[i, CODE.start + i] = 1.0
        block.o.weight.data[PCODE.start + i, i] = 1.0
        block.v.weight.data[W + i, PCODE.start + i] = 1.0
        block.o.weight.data[PCODE.start + i, W + i] = -1.0

    def copy_neurons(self, layer, words, boost):
        """One neuron per word: if that word was fetched (and is not simply the current word), raise its score."""
        block = self.m.blocks[layer]
        _, H = errors(self.U, self.b, self.here()[:20000], self.target[:20000])
        H = H.cpu().double()
        H += 0.1 * H.diagonal().mean() * torch.eye(len(H)).double()
        d = torch.linalg.solve(H, self.U.cpu().double().T).T.float().contiguous().to(DEV)
        d = d / (d * self.U).sum(1, keepdim=True)  # raises the word by 1 while disturbing the others least
        code = self.m.embed.weight.data[:, CODE]
        neurons(block, dict(peak=1.0, patterns=[(PCODE, code[words]), (CODE, -code[words])]), 0.7,
                d[words] * boost[words, None])
        delta = torch.cat([block.mlp(self.x[i:i + 200]) for i in range(0, len(self.x), 200)])
        block.down.weight.data *= self.step_size(delta[self.row, self.at].reshape(-1, D)[:, OUT])
        self.settle_mlp(block)

    def carry_previous(self, layer):
        """Put the previous word's identity back into its slot (head 0) after clearing what the copy head left (head 1)."""
        block, i = self.m.blocks[layer], torch.arange(31, device=DEV)
        pattern(block, 0, ("back", 1))
        pattern(block, 1, ("back", 0))
        block.v.weight.data[i, CODE.start + i] = 1.0
        block.o.weight.data[PCODE.start + i, i] = 1.0
        block.v.weight.data[W + i, PCODE.start + i] = 1.0
        block.o.weight.data[PCODE.start + i, W + i] = -1.0

    def output(self, ridge=0.1, samples=1500, chunk=100):
        """Re-solve each word's output row once, on the states the finished network really produces."""
        R, t = self.here()[:self.fit], self.target[:self.fit]
        one = torch.cat([R, torch.ones(len(R), 1, device=DEV)], 1)
        logq = torch.cat([(R[i:i + 2000] @ self.U.T + self.b).log_softmax(1).half() for i in range(0, len(R), 2000)])
        scale = one.pow(2).mean(0).cpu()
        dU = torch.zeros(V, one.shape[1], device=DEV)
        torch.manual_seed(0)
        for j in range(0, V, chunk):
            p, lq = t[:, j:j + chunk].float().clamp(min=1e-9), logq[:, j:j + chunk].float()
            w = ((p + lq.exp()) / 2).T
            at = torch.multinomial(w, samples, replacement=True)
            e, A = (p.log() - lq).T.gather(1, at), one[at]
            G = (A.transpose(1, 2) @ A / samples).cpu() + ridge * torch.diag(scale)
            dU[j:j + chunk] = torch.linalg.solve(G, (A.transpose(1, 2) @ e[:, :, None] / samples).cpu())[:, :, 0].to(DEV)
        r, tv = self.here()[self.fit:], self.target[self.fit:]
        U, b = self.U.clone(), self.b.clone()
        best = (self.score(r, tv), 0.0)
        for g in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
            self.U, self.b = U + g * dU[:, :-1], b + g * dU[:, -1]
            best = min(best, (self.score(r, tv), g))
        self.U, self.b = U + best[1] * dU[:, :-1], b + best[1] * dU[:, -1]
        self.m.unembed.weight.data[:, OUT], self.m.unembed.bias.data = self.U, self.b
        self.note = f"step {best[1]}, held-out counts -> {best[0]:.3f}"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--windows", type=int, default=1200)
    a.add_argument("--tau", type=float, default=2.0)
    a.add_argument("--null", type=float, default=150.0)
    a.add_argument("--big", type=float, default=BIG)
    a.add_argument("--tokens", type=int, help="count only the first so many training tokens")
    a.add_argument("--save", default="results/hand.pt")
    a = a.parse_args()
    BIG, UNIT = a.big, a.big / math.sqrt(D)
    started = time.time()
    torch.set_grad_enabled(False)
    train, dev, _ = load(a.tokens)
    dev = dev[:500]
    counts = Counts(train)
    model = LM().to(DEV)
    blank(model)
    write_tokens(model, counts, tokens=a.tokens)

    def say(name, note=""):
        print(f"{name:34s} {loss_on(model, dev):.4f}  {time.time() - started:.0f}s  {note}", flush=True)

    say("tokens")
    w = Writer(model, counts, sample_windows(train, a.windows))
    w.attention(0, [(("code",), 1), (("back", 1), 3), (("back", 2), 1), (("recent", 30.0), 3)], ridge=1.0, damp=10.0)
    say("+ block 1 context heads", w.note)
    w.pair_neurons(0)
    say("+ block 1 word-pair neurons", w.note)
    boost, overall, rate, seen = copy_boosts(counts, sample_windows(train, 6000, seed=5))
    value = boost.clamp(min=0) * seen
    value[V - 1] = 0
    words = value.topk(HIDDEN).indices
    w.copy_head(1, a.tau, a.null)
    w.attention(1, [(("skip",), 2), (("back", 1), 2), (("recent", 100.0), 2), (("recent", 8.0), 2)], ridge=1.0, damp=10.0)
    say("+ block 2 heads", w.note)
    w.copy_neurons(1, words, boost)
    say("+ block 2 copy neurons", f"typical boost {overall:.2f}, copied word is right {rate:.1%}; {w.note}")
    w.carry_previous(2)
    w.attention(2, [(("skip",), 2), (("back", 2), 2), (("back", 3), 1), (("recent", 30.0), 3)], ridge=1.0, damp=10.0)
    say("+ block 3 heads", w.note)
    w.pair_neurons(2)
    say("+ block 3 word-pair neurons", w.note)
    w.output()
    say("+ output re-solved", w.note)
    torch.save(model.state_dict(), os.path.join(ROOT, a.save))
