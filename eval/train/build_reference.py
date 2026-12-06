"""Build eval/train/reference_data.npz (run once by the gym; the output is committed).

Contents (everything the visible evaluator needs, so it never reads data/ or a submission's claims):
  * the Cora graph (features as COO, edges deduplicated without self loops), checked against the
    SHA-256 of the public Planetoid files;
  * the 40/30/30 split: training nodes, adversary nodes + labels (used both for the fine-tuning
    attack and, on this development side, for task accuracy);
  * the 50 registered identifiers and the unprotected original model's adversary-node accuracy;
  * 20 independently trained GATs (paper recipe, development seeds): their posterior
    probabilities on the training nodes, clean, after the fine-tuning attack, and after pruning;
  * the visible subset of 25 protected models scored here, and the 8 of them fine-tuned.

    python eval/train/build_reference.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate as E  # noqa: E402  (eval/train/evaluate.py)

RAW_DIR = ROOT / "data" / "downloads" / "planetoid" / "cora" / "raw"
RAW_SHA256 = {
    "ind.cora.allx": "9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543",
    "ind.cora.ally": "2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71",
    "ind.cora.graph": "58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d",
    "ind.cora.test.index": "297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875",
    "ind.cora.tx": "b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a",
    "ind.cora.ty": "41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad",
    "ind.cora.x": "23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab",
    "ind.cora.y": "94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1",
}
SPLIT_SEED = 42
INDEPENDENT_SEEDS = list(range(1000, 1020))
SUBSET_SEED = 20260606
SCORE_SUBSET_SIZE = 25
FT_SUBSET_SIZE = 8
ORIGINAL_PATH = ROOT / "data" / "original_gat.pt"
WATERMARKS_PATH = ROOT / "data" / "watermarks.json"


def load_cora(raw_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for name, digest in RAW_SHA256.items():
        got = hashlib.sha256((raw_dir / name).read_bytes()).hexdigest()
        if got != digest:
            raise SystemExit(f"{name}: sha256 {got} does not match the public Planetoid file")

    def rd(name):
        with (raw_dir / f"ind.cora.{name}").open("rb") as fh:
            return pickle.load(fh, encoding="latin1")

    x, tx, allx, y, ty, ally, graph = [rd(n) for n in ["x", "tx", "allx", "y", "ty", "ally", "graph"]]
    test_idx_reorder = np.array([int(s) for s in (raw_dir / "ind.cora.test.index").read_text().split()], dtype=np.int64)
    test_idx_range = np.sort(test_idx_reorder)
    feats = sp.vstack((allx, tx)).tolil()
    feats[test_idx_reorder, :] = feats[test_idx_range, :]
    feats = feats.tocsr().astype(np.float32)
    labels = np.vstack((ally, ty))
    labels[test_idx_reorder, :] = labels[test_idx_range, :]
    labels = labels.argmax(axis=1).astype(np.int64)
    pairs = set()
    for s, ds in graph.items():
        for d in ds:
            if int(s) != int(d):
                pairs.add((int(s), int(d)))
    edge_index = np.array(sorted(pairs), dtype=np.int64).T
    return feats.toarray(), edge_index, labels


def split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    a, b = int(0.4 * n), int(0.4 * n) + int(0.3 * n)
    return np.sort(order[:a]), np.sort(order[a:b]), np.sort(order[b:])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_independent(seed, x, edge_index, train_idx, train_y, n_classes):
    """Paper recipe: Adam lr 1e-4, wd 1e-4, 501 epochs, cosine (T_max=128, eta_min=1e-5)."""
    set_seed(seed)
    model = E.GAT(x.size(1), n_classes).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=128, eta_min=1e-5)
    for _ in range(501):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, edge_index)[train_idx], train_y)
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


def augment_original_predictions(path: Path, device: torch.device) -> None:
    """Add the fixed original's predicted classes on the eval nodes to an existing reference file
    (keeps the independent models and everything else byte-identical)."""
    with np.load(path, allow_pickle=False) as data:
        ref = {k: data[k] for k in data.files}
    full = E.load_reference(path)
    graph = E.to_graph(full, device)
    original = E.GAT(full["x"].shape[1], full["n_classes"])
    original.load_state_dict(torch.load(ORIGINAL_PATH, map_location="cpu", weights_only=True), strict=True)
    _, acc, pred = E.query(original.to(device).eval(), graph)
    print(f"original eval accuracy recomputed={acc:.6f} stored={float(ref['orig_eval_acc']):.6f}", flush=True)
    ref["orig_eval_pred"] = pred.astype(np.int64)
    np.savez_compressed(path, **ref)
    print(f"augmented {path} with orig_eval_pred ({pred.size} nodes)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(HERE / "reference_data.npz"))
    p.add_argument("--augment-original-predictions", action="store_true",
                   help="only add the original's eval-node predictions to an existing --output file")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.augment_original_predictions:
        augment_original_predictions(Path(args.output), device)
        return

    x_np, edge_index_np, labels = load_cora(RAW_DIR)
    n, n_classes = labels.shape[0], int(labels.max()) + 1
    train_idx, adv_idx, test_idx = split(n)
    watermarks = np.array([[int(c) for c in s] for s in json.loads(WATERMARKS_PATH.read_text())["watermarks"]],
                          dtype=np.uint8)
    assert watermarks.shape == (E.N_MODELS, E.N_BITS), watermarks.shape
    print(f"nodes={n} edges={edge_index_np.shape[1]} train={train_idx.size} adv={adv_idx.size} test={test_idx.size}", flush=True)

    rows, cols = np.nonzero(x_np)
    ref = {
        "x_row": rows.astype(np.int32), "x_col": cols.astype(np.int32),
        "x_val": x_np[rows, cols].astype(np.float32), "x_shape": np.array(x_np.shape, dtype=np.int64),
        "edge_index": edge_index_np, "n_classes": np.array(n_classes, dtype=np.int64),
        "train_idx": train_idx, "adv_idx": adv_idx, "adv_y": labels[adv_idx],
        "eval_idx": adv_idx, "eval_y": labels[adv_idx], "watermarks": watermarks,
    }
    graph = E.to_graph({**ref, "x": x_np}, device)

    original = E.GAT(x_np.shape[1], n_classes)
    original.load_state_dict(torch.load(ORIGINAL_PATH, map_location="cpu", weights_only=True), strict=True)
    original = original.to(device).eval()
    _, orig_acc, orig_pred = E.query(original, graph)
    ref["orig_eval_acc"] = np.array(orig_acc, dtype=np.float64)
    ref["orig_eval_pred"] = orig_pred.astype(np.int64)
    print(f"original adversary-node accuracy={orig_acc:.4f}", flush=True)

    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    train_y_t = torch.tensor(labels[train_idx], dtype=torch.long, device=device)
    clean, tuned, pruned, accs = [], [], [], []
    for seed in INDEPENDENT_SEEDS:
        model = train_independent(seed, graph["x"], graph["edge_index"], train_idx_t, train_y_t, n_classes)
        prob, acc, _ = E.query(model, graph)
        prob_f, acc_f, _ = E.query(E.finetune_(copy.deepcopy(model), graph), graph)
        prob_p, acc_p, _ = E.query(E.prune_nonzero_(copy.deepcopy(model)), graph)
        clean.append(prob[train_idx]); tuned.append(prob_f[train_idx]); pruned.append(prob_p[train_idx])
        accs.append((acc, acc_f, acc_p))
        print(f"independent seed={seed} acc={acc:.4f} ft_acc={acc_f:.4f} prune_acc={acc_p:.4f}", flush=True)
    ref["indep_clean_prob"] = np.stack(clean).astype(np.float32)
    ref["indep_ft_prob"] = np.stack(tuned).astype(np.float32)
    ref["indep_prune_prob"] = np.stack(pruned).astype(np.float32)
    ref["indep_acc"] = np.array(accs, dtype=np.float64)
    rng = np.random.default_rng(SUBSET_SEED)
    score_models = np.sort(rng.choice(E.N_MODELS, SCORE_SUBSET_SIZE, replace=False)).astype(np.int64)
    ref["score_models"] = score_models
    ref["ft_models"] = np.sort(rng.choice(score_models, FT_SUBSET_SIZE, replace=False)).astype(np.int64)
    np.savez_compressed(args.output, **ref)
    print(f"wrote {args.output}; mean independent acc={np.mean([a[0] for a in accs]):.4f}", flush=True)


if __name__ == "__main__":
    main()
