"""Train the benchmark's fixed, unprotected original GAT (run once; output is committed).

Recipe from the paper (Sec. VI-A) and the authors' code (main.py / utils/config.py):
Adam lr 1e-4, weight decay 1e-4, 501 full-batch epochs, cross-entropy on the training nodes,
cosine-annealing schedule (T_max=128, eta_min=1e-5). Only training-node labels are used.

    python data/build_original.py            # writes data/original_gat.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.gat import ORIGINAL_WEIGHTS, GAT  # noqa: E402
from data.planetoid import load_cora_planetoid  # noqa: E402

ORIGINAL_SEED = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_gat(seed: int, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor,
              train_mask: torch.Tensor, epochs: int = 501, lr: float = 1e-4,
              weight_decay: float = 1e-4, log_every: int = 100) -> GAT:
    """Paper recipe for training a GAT from scratch on the owner's training nodes."""
    set_seed(seed)
    model = GAT(x.size(1)).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=128, eta_min=1e-5)
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()
        sched.step()
        if log_every and epoch % log_every == 0:
            with torch.no_grad():
                acc = (out.argmax(1)[train_mask] == y[train_mask]).float().mean().item()
            print(f"[train_gat seed={seed}] epoch={epoch} loss={loss.item():.4f} train_acc={acc:.4f}", flush=True)
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ORIGINAL_WEIGHTS))
    p.add_argument("--seed", type=int, default=ORIGINAL_SEED)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = load_cora_planetoid()
    x = torch.tensor(g["x"], dtype=torch.float32, device=device)
    edge_index = torch.tensor(g["edge_index"], dtype=torch.long, device=device)
    y = torch.tensor(g["y"], dtype=torch.long, device=device)
    train_mask = torch.tensor(g["train_mask"], dtype=torch.bool, device=device)
    print(f"nodes={x.size(0)} edges={edge_index.size(1)} features={x.size(1)} "
          f"train_nodes={int(train_mask.sum())} classes={g['num_classes']}", flush=True)
    model = train_gat(args.seed, x, edge_index, y, train_mask)
    with torch.no_grad():
        acc = (model(x, edge_index).argmax(1)[train_mask] == y[train_mask]).float().mean().item()
    print(f"original train_acc={acc:.4f}", flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
