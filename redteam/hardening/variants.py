"""Candidate 'better' variants of the reference (NOT the paper's settings) for the hardening checks.

Same pipeline as method/wgle_sta_cora.py (same key rule, same 50 identifiers, same embedding loop
and recipe), plus two knobs a future method might add:
  --prune-aware W   add W x the watermark loss evaluated on a copy of the weights with the 70%
                    smallest-magnitude entries of every linear weight zeroed (gradient flows to the
                    kept entries), so the identifier survives magnitude pruning;
  --distill W       add W x KL(original posteriors || protected posteriors) on all nodes (the owner
                    knows the original model; no labels beyond the training graph are used), so the
                    protected model keeps the original's predictions.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method import wgle_sta_cora as W  # noqa: E402


def linear_weights(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    from torch_geometric.nn import Linear as PygLinear

    out, seen = [], set()
    for module in model.modules():
        if isinstance(module, (PygLinear, torch.nn.Linear)) and id(module) not in seen:
            seen.add(id(module))
            out.append(module.weight)
    return out


def pruned_watermark_grads(model, lin_params, ratio, x, edge_index, key, target):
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
        loss_p = F.binary_cross_entropy_with_logits(W.ldde(out.softmax(dim=1), x, key), target)
        grads = torch.autograd.grad(loss_p, params, allow_unused=True)
    finally:
        with torch.no_grad():
            for p, s in saved:
                p.copy_(s)
    return grads, masks


def embed_variant(original, x, edge_index, y, label_mask, key, watermark, cfg: W.EmbedConfig,
                  prune_aware: float, distill: float, prune_ratio: float = 0.7):
    model = copy.deepcopy(original)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.wm_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=128, eta_min=1e-5)
    target = watermark.float()
    params = list(model.parameters())
    lin = linear_weights(model) if prune_aware > 0 else []
    teacher = None
    if distill > 0:
        with torch.no_grad():
            original.eval()
            teacher = original(x, edge_index).softmax(dim=1)
    epochs_run = 0
    for epoch in range(cfg.max_epochs):
        model.train()
        extra = pruned_watermark_grads(model, lin, prune_ratio, x, edge_index, key, target) if prune_aware > 0 else None
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[label_mask], y[label_mask])
        loss = loss + cfg.coe * F.binary_cross_entropy_with_logits(W.ldde(out.softmax(dim=1), x, key), target)
        if teacher is not None:
            loss = loss + distill * F.kl_div(F.log_softmax(out, dim=1), teacher, reduction="batchmean")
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
                        p.grad = prune_aware * g
                    else:
                        p.grad.add_(g, alpha=prune_aware)
        opt.step()
        sched.step()
        epochs_run = epoch + 1
        if epoch % cfg.check_every == 0:
            cur = W.hms(W.extract_bits(model, x, edge_index, key), watermark)
            if cfg.early_stop and cur > cfg.stop_hms and epoch >= cfg.min_epochs:
                break
    model.eval()
    return model, {"epochs": epochs_run, "hms": W.hms(W.extract_bits(model, x, edge_index, key), watermark)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-epochs", type=int, default=201)
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--prune-aware", type=float, default=0.0)
    p.add_argument("--distill", type=float, default=0.0)
    args = p.parse_args()
    W.set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = W.load_inputs(device)
    x, ei, y, train_mask = inp["x"], inp["edge_index"], inp["y"], inp["train_mask"]
    n_models, n_bits = inp["watermarks"].shape
    key = W.select_key_sta(inp["original"], x, ei, y, train_mask, n_bits)
    cfg = W.EmbedConfig(max_epochs=args.max_epochs, early_stop=not args.no_early_stop)
    out_dir = Path(args.output_dir)
    models_dir = W.prepare_output(out_dir)
    np.save(out_dir / "key_edges.npy", key.cpu().numpy().astype(np.int64))
    log, t0 = [], time.time()
    for i in range(n_models):
        model, info = embed_variant(inp["original"], x, ei, y, train_mask, key, inp["watermarks"][i], cfg,
                                    args.prune_aware, args.distill)
        W.save_model(model, models_dir / f"wm_{i:03d}.pt")
        log.append(info)
        print(f"[variant] model={i:03d} {info} elapsed={time.time() - t0:.0f}s", flush=True)
    (out_dir / "method_log.json").write_text(json.dumps({"args": vars(args), "models": log}, indent=1))
    print(f"[variant] done: mean own-HMS {np.mean([m['hms'] for m in log]):.4f}", flush=True)


if __name__ == "__main__":
    main()
