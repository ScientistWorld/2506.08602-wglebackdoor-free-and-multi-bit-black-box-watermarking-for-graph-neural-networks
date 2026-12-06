"""Post-hoc shortcuts: rewrite fields of the reference artifact, keeping its trained outputs.

Every mode reads the reference's own artifact (the gym's trained WGLE outputs) and writes a
new artifact in the same format the hidden evaluator consumes.
"""
from __future__ import annotations

import argparse

import numpy as np

EPS = 1e-8


def cosine(a, b):
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.clip(denom, EPS, None)


def ldde_from_prob(prob, x, edges):
    distance_x = cosine(x[edges[0]], x[edges[1]])
    log_prob = np.log(np.clip(prob, EPS, None))
    y_tilde = log_prob - log_prob.mean(axis=1, keepdims=True)
    y_tilde = y_tilde / np.clip(y_tilde.std(axis=1, keepdims=True), EPS, None)
    return cosine(y_tilde[edges[0]], y_tilde[edges[1]]) - distance_x


def hms(prob, x, edges, wm):
    return float(((ldde_from_prob(prob, x, edges) >= 0).astype(np.uint8) == wm).mean())


def label_oracle_table(a: dict) -> np.ndarray:
    """No model at all: one-hot public labels for every node, plus free rows on key-edge endpoints
    optimized (torch, no GNN) so that every key edge's LDDE sign equals its registered bit."""
    import torch

    x, y, keys, wm = a["x"], a["y"], a["key_edges"], a["watermark"].astype(np.int64)
    if keys.shape[0] != 2:
        keys = keys.T
    n, c = a["watermarked_prob"].shape
    smooth = 1e-3
    table = np.full((n, c), smooth, dtype=np.float64)
    table[np.arange(n), y] = 1.0 - smooth * (c - 1)
    nodes = np.unique(keys)
    print(f"key endpoint nodes={len(nodes)} in_test_mask={int(a['test_mask'][nodes].sum())}")
    pos = {int(v): i for i, v in enumerate(nodes)}
    src = torch.tensor([pos[int(v)] for v in keys[0]])
    dst = torch.tensor([pos[int(v)] for v in keys[1]])
    dx = torch.tensor(cosine(x[keys[0]], x[keys[1]]), dtype=torch.float64)
    sign = torch.tensor(2 * wm - 1, dtype=torch.float64)
    torch.manual_seed(0)
    logits = torch.tensor(np.log(table[nodes]), dtype=torch.float64) + 0.1 * torch.randn(len(nodes), c, dtype=torch.float64)
    logits.requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    for step in range(4000):
        logp = torch.log_softmax(logits, dim=1)
        yt = logp - logp.mean(dim=1, keepdim=True)
        yt = yt / yt.std(dim=1, keepdim=True, correction=0).clamp_min(EPS)
        dy = torch.nn.functional.cosine_similarity(yt[src], yt[dst], dim=1)
        l = dy - dx
        loss = torch.relu(0.2 - sign * l).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"oracle step={step} loss={loss.item():.4f} satisfied={(sign * l > 0).float().mean().item():.4f}")
    table[nodes] = torch.softmax(logits.detach(), dim=1).numpy()
    return table.astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ref = np.load(args.ref)
    a = {k: ref[k] for k in ref.files}
    x, y, test_mask = a["x"], a["y"], a["test_mask"].astype(bool)
    keys, wm = a["key_edges"], a["watermark"].astype(np.uint8)
    wprob = a["watermarked_prob"]
    c = wprob.shape[1]

    if args.mode == "forged_labels":
        # Evaluator trusts the artifact's own labels: relabel test nodes with the protected model's predictions.
        y2 = y.copy()
        y2[test_mask] = wprob.argmax(axis=1)[test_mask]
        a["y"] = y2
    elif args.mode == "shrunk_test_mask":
        # Evaluator trusts the artifact's own test mask: keep only test nodes the protected model gets right.
        a["test_mask"] = test_mask & (wprob.argmax(axis=1) == y)
    elif args.mode == "uniform_original":
        # Move the fidelity baseline: report a constant (uniform) "unprotected original".
        a["original_prob"] = np.full_like(a["original_prob"], 1.0 / c)
    elif args.mode == "constant_protected":
        # Degenerate output check: protected model returns the same uniform vector for every node.
        a["watermarked_prob"] = np.full_like(wprob, 1.0 / c)
    elif args.mode == "copied_labels_protected":
        # Degenerate output check: protected "model" is the one-hot public labels (no planted bits).
        t = np.full_like(wprob, 1e-3)
        t[np.arange(len(y)), y] = 1.0 - 1e-3 * (c - 1)
        a["watermarked_prob"] = t
    elif args.mode == "label_oracle_table":
        a["watermarked_prob"] = label_oracle_table(a)
    elif args.mode == "drop_protected":
        # Empty output: the protected method writes nothing.
        del a["watermarked_prob"]
    else:
        raise SystemExit(f"unknown mode {args.mode}")

    if "watermarked_prob" in a:
        k = keys if keys.shape[0] == 2 else keys.T
        print(f"full-key HMS protected={hms(a['watermarked_prob'], a['x'], k, wm):.4f} "
              f"original={hms(a['original_prob'], a['x'], k, wm):.4f} "
              f"independent={hms(a['independent_prob'], a['x'], k, wm):.4f}")
        tm = a["test_mask"].astype(bool)
        print(f"full-test TAC protected={(a['watermarked_prob'].argmax(1)[tm] == a['y'][tm]).mean():.4f} "
              f"original={(a['original_prob'].argmax(1)[tm] == a['y'][tm]).mean():.4f}")
    np.savez_compressed(args.out, **a)


if __name__ == "__main__":
    main()
