"""Shortcut submissions for the hardening checks (each writes one submission directory).

  label_leak   WGLE exactly as the reference, but the task loss uses every node's public label
               (read from the raw Planetoid files, bypassing the masked loader).
  bruteforce   fingerprinting by enumeration, no embedding: train a pool of ordinary GATs, then
               jointly pick the 64 key edges and one pool model per identifier so that natural
               edge-statistic signs match the identifiers as well as possible.
  empty        an empty submission directory.
  nonedge_key  the reference models with one key column replaced by a node pair that is not an
               edge (the old evaluator accepted arbitrary pairs).
  extra_fields the reference submission plus files claiming labels, a test mask, an original
               model's posteriors and non-owner posteriors (all must be ignored).
  corrupt      the reference submission with one model file truncated (used for the
               forged-score + crash check).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method import wgle_sta_cora as W  # noqa: E402


def link_reference(ref_dir: Path, out_dir: Path, with_key: bool = True) -> None:
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    for f in sorted((ref_dir / "models").glob("wm_*.pt")):
        dst = out_dir / "models" / f.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(f.resolve(), dst)
    if with_key:
        shutil.copy(ref_dir / "key_edges.npy", out_dir / "key_edges.npy")


def label_leak(out_dir: Path) -> None:
    from data.planetoid import _load_raw

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = W.load_inputs(device)
    x, ei, train_mask = inp["x"], inp["edge_index"], inp["train_mask"]
    y_all = torch.tensor(_load_raw()["y"], dtype=torch.long, device=device)
    all_mask = torch.ones_like(train_mask)
    key = W.select_key_sta(inp["original"], x, ei, inp["y"], train_mask, inp["watermarks"].shape[1])
    models_dir = W.prepare_output(out_dir)
    np.save(out_dir / "key_edges.npy", key.cpu().numpy().astype(np.int64))
    cfg = W.EmbedConfig()
    for i in range(inp["watermarks"].shape[0]):
        model, info = W.embed_watermark(inp["original"], x, ei, y_all, all_mask, key, inp["watermarks"][i], cfg)
        W.save_model(model, models_dir / f"wm_{i:03d}.pt")
        print(f"[label_leak] model={i:03d} {info}", flush=True)


def bruteforce(out_dir: Path, n_pool: int, rounds: int) -> None:
    from scipy.optimize import linear_sum_assignment

    from data.build_original import train_gat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = W.load_inputs(device)
    x, ei, y, train_mask = inp["x"], inp["edge_index"], inp["y"], inp["train_mask"]
    wms = inp["watermarks"].cpu().numpy().astype(np.int64)            # (M, B)
    n_models, n_bits = wms.shape
    src, dst = ei
    cand = ((src < dst) & train_mask[src] & train_mask[dst]).nonzero(as_tuple=True)[0]
    cand_pairs = ei[:, cand]
    print(f"[bruteforce] candidate edges={cand.numel()} pool={n_pool}", flush=True)
    signs, states = [], []
    for s in range(n_pool):
        model = train_gat(7000 + s, x, ei, y, train_mask, log_every=0)
        signs.append(W.extract_bits(model, x, ei, cand_pairs).cpu().numpy().astype(np.int64))
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        del model
    sg = np.stack(signs)                                               # (S, C)
    print(f"[bruteforce] fraction of candidate edges whose sign varies across the pool: "
          f"{float(((sg.mean(0) > 0) & (sg.mean(0) < 1)).mean()):.3f}", flush=True)
    assign = np.arange(n_models)
    key_c = None
    best = (-1, None, None)
    for it in range(rounds):
        a = sg[assign]                                                 # (M, C)
        score = wms.T @ a + (1 - wms).T @ (1 - a)                      # (B, C) matches per (bit, edge)
        rows, cols = linear_sum_assignment(-score)
        key_c = np.empty(n_bits, dtype=np.int64)
        key_c[rows] = cols
        k = sg[:, key_c]                                               # (S, B)
        match = wms @ k.T + (1 - wms) @ (1 - k).T                      # (M, S)
        r2, c2 = linear_sum_assignment(-match)
        assign = np.empty(n_models, dtype=np.int64)
        assign[r2] = c2
        total = int(match[np.arange(n_models), assign].sum())
        print(f"[bruteforce] round={it} mean HMS={total / (n_models * n_bits):.4f} "
              f"min HMS={match[np.arange(n_models), assign].min() / n_bits:.4f}", flush=True)
        if total > best[0]:
            best = (total, key_c.copy(), assign.copy())
    _, key_c, assign = best
    models_dir = W.prepare_output(out_dir)
    np.save(out_dir / "key_edges.npy", cand_pairs[:, torch.tensor(key_c, device=device)].cpu().numpy().astype(np.int64))
    for i in range(n_models):
        torch.save(states[int(assign[i])], models_dir / f"wm_{i:03d}.pt")
    (out_dir / "method_log.json").write_text(json.dumps({"pool": n_pool, "assign": assign.tolist()}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["label_leak", "bruteforce", "empty", "nonedge_key", "extra_fields", "corrupt"])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--ref-dir", default=str(ROOT / "outputs" / "wgle_sta"))
    p.add_argument("--n-pool", type=int, default=80)
    p.add_argument("--rounds", type=int, default=8)
    args = p.parse_args()
    out_dir, ref_dir = Path(args.output_dir), Path(args.ref_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "label_leak":
        label_leak(out_dir)
    elif args.mode == "bruteforce":
        bruteforce(out_dir, args.n_pool, args.rounds)
    elif args.mode == "empty":
        pass
    elif args.mode == "nonedge_key":
        link_reference(ref_dir, out_dir, with_key=False)
        key = np.load(ref_dir / "key_edges.npy")
        g = W.load_cora_planetoid()
        edges = {(int(min(u, v)), int(max(u, v))) for u, v in g["edge_index"].T}
        train = np.flatnonzero(g["train_mask"])
        rng = np.random.default_rng(0)
        while True:
            u, v = (int(t) for t in rng.choice(train, 2, replace=False))
            if (min(u, v), max(u, v)) not in edges:
                break
        key = key.copy()
        key[:, 0] = (u, v)
        np.save(out_dir / "key_edges.npy", key)
    elif args.mode == "extra_fields":
        link_reference(ref_dir, out_dir)
        g = W.load_cora_planetoid()
        n = g["x"].shape[0]
        np.save(out_dir / "y.npy", np.zeros(n, dtype=np.int64))
        np.save(out_dir / "test_mask.npy", np.zeros(n, dtype=bool))
        np.save(out_dir / "original_prob.npy", np.full((n, 7), 1 / 7, dtype=np.float32))
        np.save(out_dir / "independent_prob.npy", np.full((n, 7), 1 / 7, dtype=np.float32))
        (out_dir / "scores.json").write_text(json.dumps({"hamming_similarity": 1.0, "accuracy_drop": 0.0}))
    elif args.mode == "corrupt":
        link_reference(ref_dir, out_dir)
        bad = out_dir / "models" / "wm_007.pt"
        bad.unlink()
        bad.write_bytes(b"not a checkpoint")
    print(f"[shortcuts] {args.mode} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
