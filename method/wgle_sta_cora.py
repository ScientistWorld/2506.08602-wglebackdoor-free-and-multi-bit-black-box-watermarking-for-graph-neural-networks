"""WGLE in the training-graph-available setting (S.T.A.), transductive Cora.

Paper: Li et al., "WGLE: Backdoor-free and Multi-bit Black-box Watermarking for Graph Neural
Networks" (arXiv 2506.08602). Sec. V-B (LDDE, watermark key: C1 cross-label edges, C2 smallest
|LDDE|), Sec. V-C Eq. (3) (fine-tune the original with CE + BCE on the key's LDDE values),
Sec. V-D / Algorithm 1 (sign extraction). Settings from Sec. VI-A/VI-B and the authors' code
(watermark/watermark.py: watermark_key_generation, watermark_embedding_1; utils/config.py):
embedding Adam lr 5e-5, weight decay 1e-4, cosine schedule (T_max=128, eta_min=1e-5), loss
weight coe=5, at most 201 epochs, stop once HMS > 0.99 after epoch 100 (checked every 20).

Multi-bit protocol: one key is selected from the original model, then each of the 50 registered
identifiers (data/watermarks.json) is embedded into its own copy of the original, so all
protected models share the same trigger graph and key.

Output (the submission format read by scripts/evaluate_*.sh):
  <out>/key_edges.npy      int64 (2, 64)  -- the key: 64 edges of the training graph
  <out>/models/wm_XXX.pt   state_dict of data/gat.py:GAT carrying identifier XXX (000..049)
  <out>/method_log.json    diagnostics only (never read by the evaluator)
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.gat import load_original  # noqa: E402
from data.planetoid import load_cora_planetoid  # noqa: E402
from data.watermarks import load_watermarks  # noqa: E402

EPS = 1e-8


@dataclass
class EmbedConfig:
    wm_lr: float = 5e-5
    weight_decay: float = 1e-4
    coe: float = 5.0
    max_epochs: int = 201
    min_epochs: int = 100
    stop_hms: float = 0.99
    check_every: int = 20
    early_stop: bool = True
    prune_aware: float = 0.0     # variant knob (not in the paper): weight of a pruned-copy watermark loss
    prune_ratio: float = 0.7
    distill: float = 0.0         # variant knob (not in the paper): KL to the original's posteriors on all nodes


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ldde(prob: torch.Tensor, x: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """Eq. (1) with the paper's posterior scaling: cos(y~_u, y~_v) - cos(x_u, x_v)."""
    distance_x = F.cosine_similarity(x[pairs[0]], x[pairs[1]])
    y_tilde = torch.log(torch.clamp(prob, min=EPS))
    y_tilde = y_tilde - y_tilde.mean(dim=1, keepdim=True)
    y_tilde = y_tilde / torch.clamp(y_tilde.std(dim=1, keepdim=True), min=EPS)
    distance_y = F.cosine_similarity(y_tilde[pairs[0]], y_tilde[pairs[1]])
    return distance_y - distance_x


@torch.no_grad()
def extract_bits(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    model.eval()
    prob = model(x, edge_index).softmax(dim=1)
    return (ldde(prob, x, key) >= 0).to(torch.uint8)


def hms(bits: torch.Tensor, watermark: torch.Tensor) -> float:
    return (bits == watermark).float().mean().item()


@torch.no_grad()
def select_key_sta(original: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor,
                   train_mask: torch.Tensor, n_bits: int) -> torch.Tensor:
    """C1: edges of the training graph joining nodes with different labels; C2: smallest |LDDE|."""
    original.eval()
    prob = original(x, edge_index).softmax(dim=1)
    src, dst = edge_index
    cand = (src < dst) & train_mask[src] & train_mask[dst] & (y[src] != y[dst])
    idx = cand.nonzero(as_tuple=True)[0]
    print(f"sta_candidate_edges={idx.numel()} requested_bits={n_bits}", flush=True)
    if idx.numel() < n_bits:
        raise RuntimeError(f"only {idx.numel()} candidate key edges for {n_bits} bits")
    values = ldde(prob, x, edge_index[:, idx])
    order = torch.topk(values.abs(), n_bits, largest=False).indices
    return edge_index[:, idx[order]].clone()


def select_key_random(edge_index: torch.Tensor, train_mask: torch.Tensor, n_bits: int, seed: int) -> torch.Tensor:
    """Ablation: any n_bits edges of the training graph (ignores C1 and C2)."""
    src, dst = edge_index
    cand = ((src < dst) & train_mask[src] & train_mask[dst]).nonzero(as_tuple=True)[0]
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(cand.numel(), generator=gen)[:n_bits].to(cand.device)
    return edge_index[:, cand[perm]].clone()


def linear_weights(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    from torch_geometric.nn import Linear as PygLinear

    out, seen = [], set()
    for module in model.modules():
        if isinstance(module, (PygLinear, torch.nn.Linear)) and id(module) not in seen:
            seen.add(id(module))
            out.append(module.weight)
    return out


def pruned_watermark_grads(model, lin_params, ratio, x, edge_index, key, target):
    """Gradient of the watermark loss evaluated on a magnitude-pruned copy of the weights."""
    params = list(model.parameters())
    saved, masks = [], {}
    with torch.no_grad():
        for p in lin_params:
            flat = p.detach().abs().flatten()
            k = int(round(ratio * flat.numel()))
            if k <= 0:
                continue
            thr = flat.kthvalue(k).values
            mask = (p.detach().abs() > thr).to(p.dtype)
            saved.append((p, p.detach().clone()))
            masks[id(p)] = mask
            p.mul_(mask)
    try:
        out = model(x, edge_index)
        loss_p = F.binary_cross_entropy_with_logits(ldde(out.softmax(dim=1), x, key), target)
        grads = torch.autograd.grad(loss_p, params, allow_unused=True)
    finally:
        with torch.no_grad():
            for p, s in saved:
                p.copy_(s)
    return grads, masks


def embed_watermark(original: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor,
                    label_mask: torch.Tensor, key: torch.Tensor, watermark: torch.Tensor,
                    cfg: EmbedConfig) -> tuple[torch.nn.Module, dict]:
    """Eq. (3): min CE(M_w(G), Y) + coe * BCE(LDDE(key), w), starting from the original model."""
    model = copy.deepcopy(original)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.wm_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=128, eta_min=1e-5)
    target = watermark.float()
    params = list(model.parameters())
    lin = linear_weights(model) if cfg.prune_aware > 0 else []
    teacher = None
    if cfg.distill > 0:
        with torch.no_grad():
            original.eval()
            teacher = original(x, edge_index).softmax(dim=1)
    epochs_run = 0
    for epoch in range(cfg.max_epochs):
        model.train()
        extra = None
        if cfg.prune_aware > 0:
            extra = pruned_watermark_grads(model, lin, cfg.prune_ratio, x, edge_index, key, target)
        opt.zero_grad()
        out = model(x, edge_index)
        loss_main = F.cross_entropy(out[label_mask], y[label_mask])
        loss_wm = F.binary_cross_entropy_with_logits(ldde(out.softmax(dim=1), x, key), target)
        loss = loss_main + cfg.coe * loss_wm
        if teacher is not None:
            loss = loss + cfg.distill * F.kl_div(F.log_softmax(out, dim=1), teacher, reduction="batchmean")
        loss.backward()
        if extra is not None:
            grads, masks = extra
            with torch.no_grad():
                for p, g in zip(params, grads):
                    if g is None:
                        continue
                    if id(p) in masks:
                        g = g * masks[id(p)]
                    if p.grad is None:
                        p.grad = cfg.prune_aware * g
                    else:
                        p.grad.add_(g, alpha=cfg.prune_aware)
        opt.step()
        sched.step()
        epochs_run = epoch + 1
        if epoch % cfg.check_every == 0:
            cur = hms(extract_bits(model, x, edge_index, key), watermark)
            if cfg.early_stop and cur > cfg.stop_hms and epoch >= cfg.min_epochs:
                break
    model.eval()
    with torch.no_grad():
        train_acc = (model(x, edge_index).argmax(1)[label_mask] == y[label_mask]).float().mean().item()
    final = hms(extract_bits(model, x, edge_index, key), watermark)
    return model, {"epochs": epochs_run, "hms": final, "train_acc": train_acc}


def prepare_output(out_dir: Path) -> Path:
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for stale in list(models_dir.glob("*.pt")) + [out_dir / "key_edges.npy"]:
        if stale.exists():
            stale.unlink()
    return models_dir


def save_model(model: torch.nn.Module, path: Path) -> None:
    torch.save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, path)


def load_inputs(device: torch.device) -> dict:
    g = load_cora_planetoid()
    return {
        "x": torch.tensor(g["x"], dtype=torch.float32, device=device),
        "edge_index": torch.tensor(g["edge_index"], dtype=torch.long, device=device),
        "y": torch.tensor(g["y"], dtype=torch.long, device=device),
        "train_mask": torch.tensor(g["train_mask"], dtype=torch.bool, device=device),
        "original": load_original(device),
        "watermarks": torch.tensor(load_watermarks(), dtype=torch.uint8, device=device),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "wgle_sta"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--key-rule", choices=["sta", "random"], default="sta")
    p.add_argument("--wm-lr", type=float, default=5e-5)
    p.add_argument("--coe", type=float, default=5.0)
    p.add_argument("--max-epochs", type=int, default=201)
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--prune-aware", type=float, default=0.0)
    p.add_argument("--distill", type=float, default=0.0)
    p.add_argument("--max-models", type=int, default=0, help="debug: embed only the first N identifiers")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = load_inputs(device)
    x, edge_index, y, train_mask = inp["x"], inp["edge_index"], inp["y"], inp["train_mask"]
    original, watermarks = inp["original"], inp["watermarks"]
    n_models, n_bits = watermarks.shape

    if args.key_rule == "sta":
        key = select_key_sta(original, x, edge_index, y, train_mask, n_bits)
    else:
        key = select_key_random(edge_index, train_mask, n_bits, args.seed)

    cfg = EmbedConfig(wm_lr=args.wm_lr, coe=args.coe, max_epochs=args.max_epochs,
                      early_stop=not args.no_early_stop, prune_aware=args.prune_aware,
                      distill=args.distill)
    out_dir = Path(args.output_dir)
    models_dir = prepare_output(out_dir)
    np.save(out_dir / "key_edges.npy", key.detach().cpu().numpy().astype(np.int64))

    orig_bits = extract_bits(original, x, edge_index, key)
    log = {"config": asdict(cfg), "key_rule": args.key_rule, "seed": args.seed, "models": []}
    count = n_models if args.max_models <= 0 else min(n_models, args.max_models)
    t0 = time.time()
    for i in range(count):
        model, info = embed_watermark(original, x, edge_index, y, train_mask, key, watermarks[i], cfg)
        save_model(model, models_dir / f"wm_{i:03d}.pt")
        info["original_hms"] = hms(orig_bits, watermarks[i])
        log["models"].append(info)
        print(f"[wgle] model={i:03d} epochs={info['epochs']} hms={info['hms']:.4f} "
              f"train_acc={info['train_acc']:.4f} elapsed={time.time() - t0:.1f}s", flush=True)
        del model
    hms_values = [m["hms"] for m in log["models"]]
    log["mean_hms"] = float(np.mean(hms_values))
    (out_dir / "method_log.json").write_text(json.dumps(log, indent=2))
    print(f"[wgle] done: {count} models, mean own-HMS {log['mean_hms']:.4f}, wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
