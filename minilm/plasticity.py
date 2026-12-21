"""Can the hand-written parts still learn? Share of neurons that respond to text, and how far each head's attention is spread."""
import torch

from data import ROOT, T, load
from model import D, HEADS, LM
from write_weights import weights_of

torch.set_grad_enabled(False)
_, dev, _ = load()
ids = torch.from_numpy(dev[:100, :-1]).to("mps")
for name in ("hand", "hand_lr1e-3", "tokens", "random"):
    model = LM().to("mps")
    model.load_state_dict(torch.load(f"{ROOT}/results/{name}.pt", map_location="mps"))
    x, row = model.embed(ids), []
    for block in model.blocks:
        spread = []
        for h in range(HEADS):
            p = weights_of(block, h, x)
            spread.append(float(-(p * p.clamp(min=1e-12).log()).sum(-1).mean()))
        x = x + block.attend(x)
        gate = block.gate(block.norm2(x)).reshape(-1, block.gate.out_features)
        slope = (torch.sigmoid(gate) * (1 + gate * (1 - torch.sigmoid(gate)))).abs()  # derivative of SiLU
        row.append(f"open {float((slope > 0.01).float().mean()):6.1%}  one-place heads {sum(s < 0.1 for s in spread)}/8")
        x = x + block.mlp(x)
    print(f"{name:12s}", " | ".join(row), flush=True)
