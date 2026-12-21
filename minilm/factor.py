"""Fit the counted bigram table p(y | x) into log q = E[x] @ U[y] + b[y] by alternating weighted least squares.

Each half-step is a closed-form solve: errors are log p - log q, and a word counts as much as either side believes in it,
(p + q) / 2. No gradient descent, but it does repeat, so it is closer to fitting than a single count would be.
"""
import time

import torch

DEV = "mps"


def solve(G, h):
    return torch.linalg.solve(G.cpu(), h.cpu()[:, :, None])[:, :, 0].to(DEV)


def half_step(fixed, rows_e, rows_w, ridge, centre):
    """For every row i: d_i = argmin sum_j w_ij (e_ij - d_i . fixed_j)^2 + ridge |d_i|^2."""
    G = torch.einsum("ij,jk,jl->ikl", rows_w, fixed, fixed) if False else \
        torch.matmul(fixed.T[None] * rows_w[:, None, :], fixed)
    h = (rows_w * rows_e) @ fixed
    if centre:  # the softmax ignores a constant added to a whole row
        m, e = rows_w @ fixed, (rows_w * rows_e).sum(1, keepdim=True)
        G, h = G - m[:, :, None] * m[:, None, :], h - m * e
    G = G + ridge * torch.eye(fixed.shape[1], device=DEV)
    return solve(G, h)


def factor(p, freq, logu, dims, rounds=2, ridge_e=2e-3, ridge_u=2e-3, chunk=200, report=None):
    V = len(p)
    p, freq, logu = p.to(DEV), freq.to(DEV), logu.to(DEV)
    logp = p.log()
    M = logp - logu
    A = (freq.sqrt()[:, None] * (M - freq @ M) * logu.exp().sqrt()).cpu()
    torch.manual_seed(0)
    u, s, v = torch.svd_lowrank(A, q=dims + 40, niter=3)
    half = s[:dims].sqrt()
    E = (u[:, :dims] * half).to(DEV) / freq.sqrt()[:, None]
    U = (v[:, :dims] * half).to(DEV) / logu.exp().sqrt()[:, None]
    b = logu + freq @ M
    scale = (freq @ E.pow(2)).sqrt()  # unit variance per embedding channel
    E, U = E / scale, U * scale
    started = time.time()
    if report:
        report("svd", E, U, b)
    for r in range(rounds):
        dE = torch.empty_like(E)
        for i in range(0, V, chunk):
            logq = (E[i:i + chunk] @ U.T + b).log_softmax(1)
            dE[i:i + chunk] = half_step(U, logp[i:i + chunk] - logq, (p[i:i + chunk] + logq.exp()) / 2, ridge_e, True)
        E = E + dE
        if report:
            report(f"round {r + 1} E {time.time() - started:.0f}s", E, U, b)
        logq = (E @ U.T + b).log_softmax(1)
        one = torch.cat([E, torch.ones(V, 1, device=DEV)], 1)
        w, e = freq[:, None] * (p + logq.exp()) / 2, logp - logq
        w = w / w.sum(0)
        for j in range(0, V, chunk):
            d = half_step(one, e[:, j:j + chunk].T, w[:, j:j + chunk].T, ridge_u, False)
            U[j:j + chunk] += d[:, :-1]
            b[j:j + chunk] += d[:, -1]
        if report:
            report(f"round {r + 1} U {time.time() - started:.0f}s", E, U, b)
    return E, U, b


if __name__ == "__main__":
    from data import load
    from write_weights import Counts
    train, dev, _ = load()
    dev = dev[:500]
    counts = Counts(train)
    x, y = (torch.from_numpy(a.reshape(-1)).to(DEV) for a in (dev[:, :-1], dev[:, 1:]))
    P = counts.bigram.to(DEV)
    print("full table", -P[x, y].log().mean().item(), flush=True)

    def report(name, E, U, b):
        loss = -torch.cat([(E[x[i:i + 4000]] @ U.T + b).log_softmax(1).gather(1, y[i:i + 4000, None])
                           for i in range(0, len(x), 4000)]).mean().item()
        print(name, round(loss, 4), flush=True)

    factor(counts.bigram, counts.freq, counts.uni.log(), 448, report=report)
