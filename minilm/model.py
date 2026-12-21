"""One small, ordinary transformer. The trained and the hand-written model are both instances of this class."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import T, V

D, DEPTH, HEADS, HIDDEN = 512, 3, 8, 2048


class Block(nn.Module):
    drop = 0.0

    def __init__(self, heads=HEADS, hidden=HIDDEN):
        super().__init__()
        self.heads, inner = heads, heads * (D // HEADS)  # heads are always 64 wide
        self.norm1, self.norm2 = nn.RMSNorm(D, eps=1e-6), nn.RMSNorm(D, eps=1e-6)
        self.q, self.k, self.v = (nn.Linear(D, inner, bias=False) for _ in range(3))
        self.o = nn.Linear(inner, D, bias=False)
        self.distance = nn.Parameter(torch.zeros(heads, T))  # attention score added for looking n tokens back
        self.up, self.gate, self.down = nn.Linear(D, hidden), nn.Linear(D, hidden), nn.Linear(hidden, D, bias=False)

    def attend(self, x):
        B, L, _ = x.shape
        h = self.norm1(x)
        q, k, v = (f(h).view(B, L, self.heads, D // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        back = torch.arange(L, device=x.device)[:, None] - torch.arange(L, device=x.device)[None]
        mask = self.distance[:, back.clamp(min=0)].masked_fill(back < 0, float("-inf"))
        return self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None].to(q.dtype))
                      .transpose(1, 2).reshape(B, L, -1))

    def mlp(self, x):
        h = self.norm2(x)
        return self.down(self.up(h) * F.silu(self.gate(h)))

    def forward(self, x):
        x = x + F.dropout(self.attend(x), self.drop, self.training)
        return x + F.dropout(self.mlp(x), self.drop, self.training)


class LM(nn.Module):
    def __init__(self, heads=HEADS, hidden=HIDDEN):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Block(heads, hidden) for _ in range(DEPTH))
        self.norm = nn.RMSNorm(D, eps=1e-6)
        self.unembed = nn.Linear(D, V)
        for name, p in self.named_parameters():
            if p.dim() == 2 and "distance" not in name:
                nn.init.normal_(p, std=0.02)

    def features(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, ids):
        return self.unembed(self.features(ids))


def place_inside(model, written):
    """Copy a smaller written model into the first heads and neurons of a wider one.

    The remaining heads and neurons keep their random input weights, so they are open and can learn at once. Their output
    weights start at zero, so the wide model begins as exactly the same function as the written one.
    """
    state = model.state_dict()
    for name, small in written.items():
        big = state[name]
        if big.shape == small.shape:
            big.copy_(small)
        else:
            if name.endswith(("o.weight", "down.weight")):
                big.zero_()
            big[tuple(slice(0, n) for n in small.shape)] = small


def loss_on(model, windows, device="mps", batch=50):
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(windows), batch):
            w = torch.as_tensor(windows[i:i + batch], device=device)
            total += float(F.cross_entropy(model(w[:, :-1]).float().reshape(-1, V), w[:, 1:].reshape(-1), reduction="sum"))
    return total / (len(windows) * (windows.shape[1] - 1))
