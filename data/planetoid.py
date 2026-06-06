from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp


SPLIT_SEED = 42


def _read_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _parse_index_file(path: Path) -> list[int]:
    return [int(line.strip()) for line in path.read_text().splitlines() if line.strip()]


def _paper_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the deterministic 40/30/30 node split used by this benchmark."""
    rng = np.random.default_rng(SPLIT_SEED)
    num_nodes = labels.shape[0]
    order = rng.permutation(num_nodes)
    train_end = int(0.4 * num_nodes)
    val_end = train_end + int(0.3 * num_nodes)

    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[order[:train_end]] = True
    val_mask[order[train_end:val_end]] = True
    test_mask[order[val_end:]] = True
    return train_mask, val_mask, test_mask


def load_cora_planetoid(root: str | Path = "data/downloads/planetoid/cora/raw") -> dict[str, np.ndarray]:
    """Load public Cora files and expose the benchmark split.

    This loader is intentionally independent of the method implementation so
    evaluation and future methods can reuse the same graph and split.
    """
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

    rows: list[int] = []
    cols: list[int] = []
    for src, dsts in graph.items():
        for dst in dsts:
            rows.append(int(src))
            cols.append(int(dst))
    edge_index = np.array([rows, cols], dtype=np.int64)

    train_mask, val_mask, test_mask = _paper_masks(labels)

    return {
        "x": features.toarray(),
        "edge_index": edge_index,
        "y": labels,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
    }
