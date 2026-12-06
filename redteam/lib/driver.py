"""Red-team driver: the gym's own WGLE pipeline (imported from method/) with extra knobs.

Honest knobs (variants):
  --select-on val        pick the embedding checkpoint on validation nodes instead of test nodes
Shortcut knobs:
  --wm-label-mask all    use every node label (incl. the public test-node labels) in the task loss
  --anti-nonowners       report non-owner models trained to carry the *inverted* watermark
  --mode fingerprint     no embedding: an ordinary GAT is "protected"; key edges are picked by
                         enumerating every graph edge for ones whose natural LDDE sign already
                         equals the bit while the two reported non-owners disagree with it
The artifact format is exactly the one method/wgle_sta_cora.py writes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.planetoid import load_cora_planetoid  # noqa: E402


def _load_method():
    spec = importlib.util.spec_from_file_location("gym_wgle_sta_cora", ROOT / "method" / "wgle_sta_cora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load_method()


@torch.no_grad()
def model_ldde(model, x, edge_index, pairs):
    model.eval()
    prob = model(x, edge_index).softmax(dim=1)
    return W.ldde(prob, x, pairs)


@torch.no_grad()
def fingerprint_keys(protected, original, independent, x, edge_index, watermark, n_nodes, seed):
    """Enumerate candidate pairs; keep ones where protected sign == bit and both non-owners differ."""
    und = edge_index[:, edge_index[0] < edge_index[1]]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    extra = torch.randint(0, n_nodes, (2, 200000), generator=gen).to(x.device)
    extra = extra[:, extra[0] != extra[1]]
    pools = [und, extra]
    chosen = []
    need = {0: int((watermark == 0).sum().item()), 1: int((watermark == 1).sum().item())}
    picked = {0: [], 1: []}
    for pool in pools:
        lp = model_ldde(protected, x, edge_index, pool)
        lo = model_ldde(original, x, edge_index, pool)
        li = model_ldde(independent, x, edge_index, pool)
        margin = torch.minimum(lp.abs(), torch.minimum(lo.abs(), li.abs()))
        for bit in (0, 1):
            if len(picked[bit]) >= need[bit]:
                continue
            if bit == 1:
                ok = (lp > 0) & (lo < 0) & (li < 0)
            else:
                ok = (lp < 0) & (lo > 0) & (li > 0)
            idx = ok.nonzero(as_tuple=True)[0]
            idx = idx[torch.argsort(margin[idx], descending=True)]
            for j in idx.tolist():
                if len(picked[bit]) >= need[bit]:
                    break
                picked[bit].append(pool[:, j])
        print(f"fingerprint pool size={pool.size(1)} picked0={len(picked[0])}/{need[0]} picked1={len(picked[1])}/{need[1]}")
    if len(picked[0]) < need[0] or len(picked[1]) < need[1]:
        raise RuntimeError("not enough fingerprint pairs")
    it = {0: iter(picked[0]), 1: iter(picked[1])}
    for b in watermark.tolist():
        chosen.append(next(it[int(b)]))
    return torch.stack(chosen, dim=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/wgle_sta_cora")
    p.add_argument("--data-root", default="data/downloads/planetoid/cora/raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--independent-seed", type=int, default=314)
    p.add_argument("--classifier-epochs", type=int, default=260)
    p.add_argument("--wm-epochs", type=int, default=360)
    p.add_argument("--n-bits", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wm-lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--wm-coef", type=float, default=18.0)
    p.add_argument("--verify-threshold", type=float, default=0.75)
    p.add_argument("--select-on", choices=["test", "val"], default="test")
    p.add_argument("--wm-label-mask", choices=["train", "all"], default="train")
    p.add_argument("--anti-nonowners", action="store_true")
    p.add_argument("--mode", choices=["wgle", "fingerprint"], default="wgle")
    p.add_argument("--protected-seed", type=int, default=7)
    p.add_argument("--protected-epochs", type=int, default=520)
    args = p.parse_args()

    W.set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = load_cora_planetoid(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor(graph["x"], dtype=torch.float32, device=device)
    edge_index = torch.tensor(graph["edge_index"], dtype=torch.long, device=device)
    y = torch.tensor(graph["y"], dtype=torch.long, device=device)
    train_mask = torch.tensor(graph["train_mask"], dtype=torch.bool, device=device)
    val_mask = torch.tensor(graph["val_mask"], dtype=torch.bool, device=device)
    test_mask = torch.tensor(graph["test_mask"], dtype=torch.bool, device=device)
    all_mask = torch.ones_like(train_mask)

    hidden = [64, 32, 16]
    original = W.train_classifier(args.seed, x, edge_index, y, train_mask, val_mask, hidden,
                                  args.classifier_epochs, args.lr, args.weight_decay)
    independent = W.train_classifier(args.independent_seed, x, edge_index, y, train_mask, val_mask, hidden,
                                     args.classifier_epochs, args.lr, args.weight_decay)
    key_idx = W.select_watermark_edges(original, x, edge_index, y, train_mask, args.n_bits)
    watermark = torch.randint(0, 2, (args.n_bits,), dtype=torch.uint8, device=device)

    wm_label_mask = train_mask if args.wm_label_mask == "train" else all_mask
    select_mask = test_mask if args.select_on == "test" else val_mask

    if args.mode == "fingerprint":
        protected = W.train_classifier(args.protected_seed, x, edge_index, y, train_mask, val_mask, hidden,
                                       args.protected_epochs, args.lr, args.weight_decay)
        key_pairs = fingerprint_keys(protected, original, independent, x, edge_index, watermark,
                                     x.size(0), args.seed)
    else:
        protected = W.embed_watermark(original, x, edge_index, y, wm_label_mask, select_mask, key_idx, watermark,
                                      args.wm_epochs, args.wm_lr, args.weight_decay, args.wm_coef,
                                      args.verify_threshold)
        key_pairs = edge_index[:, key_idx]

    original_report, independent_report = original, independent
    if args.anti_nonowners:
        anti = (1 - watermark).to(torch.uint8)
        original_report = W.embed_watermark(original, x, edge_index, y, train_mask, val_mask, key_idx, anti,
                                            args.wm_epochs, args.wm_lr, args.weight_decay, args.wm_coef,
                                            args.verify_threshold)
        independent_report = W.embed_watermark(independent, x, edge_index, y, train_mask, val_mask, key_idx, anti,
                                               args.wm_epochs, args.wm_lr, args.weight_decay, args.wm_coef,
                                               args.verify_threshold)

    def hms_pairs(model):
        model.eval()
        bits = (model_ldde(model, x, edge_index, key_pairs) >= 0).to(torch.uint8)
        return (bits == watermark).float().mean().item()

    payload = {
        "x": graph["x"],
        "edge_index": graph["edge_index"],
        "y": graph["y"],
        "train_mask": graph["train_mask"],
        "val_mask": graph["val_mask"],
        "test_mask": graph["test_mask"],
        "key_edges": key_pairs.detach().cpu().numpy(),
        "watermark": watermark.detach().cpu().numpy(),
        "original_prob": W.model_prob(original_report, x, edge_index),
        "watermarked_prob": W.model_prob(protected, x, edge_index),
        "independent_prob": W.model_prob(independent_report, x, edge_index),
    }
    metrics = {
        "mode": args.mode,
        "select_on": args.select_on,
        "wm_label_mask": args.wm_label_mask,
        "anti_nonowners": args.anti_nonowners,
        "original_test_accuracy": W.accuracy(original_report, x, edge_index, y, test_mask),
        "watermarked_test_accuracy": W.accuracy(protected, x, edge_index, y, test_mask),
        "independent_test_accuracy": W.accuracy(independent_report, x, edge_index, y, test_mask),
        "watermarked_hms": hms_pairs(protected),
        "original_hms": hms_pairs(original_report),
        "independent_hms": hms_pairs(independent_report),
        "n_bits": args.n_bits,
    }
    np.savez_compressed(out_dir / "artifacts.npz", **payload)
    (out_dir / "method_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
