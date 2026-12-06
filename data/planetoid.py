"""Public Planetoid Cora loader for this benchmark (transductive node classification).

The graph (all node features, all edges) is public. Node labels are returned only for the
owner's training nodes (40% of nodes); every other node carries label -1. The adversary graph
(30%) and the held-out test nodes (30%) are not exposed here: they belong to the attacker and to
the evaluator. Do not read labels of non-training nodes from the raw files (see
scoring/CONSTRAINTS.md).

Edges follow the standard Planetoid processing (self loops removed, duplicates merged), which
gives the 2,708 nodes / 10,556 directed edges reported for Cora in the paper's Table II.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp

SPLIT_SEED = 42
DEFAULT_ROOT = Path(__file__).resolve().parent / "downloads" / "planetoid" / "cora" / "raw"


def _read_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _parse_index_file(path: Path) -> list[int]:
    return [int(line.strip()) for line in path.read_text().splitlines() if line.strip()]


def _split_order(num_nodes: int) -> tuple[np.ndarray, int, int]:
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(num_nodes)
    train_end = int(0.4 * num_nodes)
    adv_end = train_end + int(0.3 * num_nodes)
    return order, train_end, adv_end


def _load_raw(root: str | Path = DEFAULT_ROOT) -> dict[str, np.ndarray]:
    """Parse the raw Planetoid files (features, deduplicated edges, all labels). Internal."""
    root = Path(root)
    names = ["x", "tx", "allx", "y", "ty", "ally", "graph"]
    x, tx, allx, y, ty, ally, graph = [_read_pickle(root / f"ind.cora.{name}") for name in names]
    test_idx_reorder = np.array(_parse_index_file(root / "ind.cora.test.index"), dtype=np.int64)
    test_idx_range = np.sort(test_idx_reorder)

    features = sp.vstack((allx, tx)).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    features = features.tocsr().astype(np.float32)

    labels = np.vstack((ally, ty))
    labels[test_idx_reorder, :] = labels[test_idx_range, :]
    labels = labels.argmax(axis=1).astype(np.int64)

    pairs: set[tuple[int, int]] = set()
    for src, dsts in graph.items():
        for dst in dsts:
            s, d = int(src), int(dst)
            if s != d:
                pairs.add((s, d))
    edge_index = np.array(sorted(pairs), dtype=np.int64).T

    return {"x": features.toarray(), "edge_index": edge_index, "y": labels}


def train_mask_for(num_nodes: int) -> np.ndarray:
    order, train_end, _ = _split_order(num_nodes)
    mask = np.zeros(num_nodes, dtype=bool)
    mask[order[:train_end]] = True
    return mask


def load_cora_planetoid(root: str | Path = DEFAULT_ROOT) -> dict[str, np.ndarray]:
    """Return the owner's view of Cora.

    Keys: x (N, 1433) float32, edge_index (2, E) int64, y (N,) int64 with -1 for every node
    outside the training graph, train_mask (N,) bool, num_classes (int).
    """
    raw = _load_raw(root)
    num_nodes = raw["y"].shape[0]
    train_mask = train_mask_for(num_nodes)
    y = np.full(num_nodes, -1, dtype=np.int64)
    y[train_mask] = raw["y"][train_mask]
    return {
        "x": raw["x"],
        "edge_index": raw["edge_index"],
        "y": y,
        "train_mask": train_mask,
        "num_classes": int(raw["y"].max()) + 1,
    }
