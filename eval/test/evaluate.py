from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EPS = 1e-8
EXPERIMENT = "cora_transductive_sta_effectiveness_fidelity"
SLICE = "test"
SPLIT_SEED = 20260606
PROBABILITY_NAME_MAP = {
    "original_prob": "original_gat",
    "watermarked_prob": "wgle_sta",
    "independent_prob": "independent_gat",
}


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.clip(denom, EPS, None)


def normalize_key_edges(key_edges: np.ndarray) -> np.ndarray:
    if key_edges.ndim != 2:
        raise ValueError(f"key_edges must be 2D, got shape {key_edges.shape}")
    if key_edges.shape[0] == 2:
        return key_edges
    if key_edges.shape[1] == 2:
        return key_edges.T
    raise ValueError(f"key_edges must have one axis of size 2, got {key_edges.shape}")


def split_test_mask(labels: np.ndarray, test_mask: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(test_mask)
    selected: list[np.ndarray] = []
    rng = np.random.default_rng(SPLIT_SEED)
    for label in np.unique(labels[idx]):
        class_idx = idx[labels[idx] == label].copy()
        rng.shuffle(class_idx)
        cut = (len(class_idx) + 1) // 2
        selected.append(class_idx[cut:])
    slice_mask = np.zeros_like(test_mask, dtype=bool)
    if selected:
        slice_mask[np.concatenate(selected)] = True
    return slice_mask


def split_key_indices(num_bits: int) -> np.ndarray:
    rng = np.random.default_rng(SPLIT_SEED + 17)
    order = rng.permutation(num_bits)
    cut = (num_bits + 1) // 2
    return np.sort(order[cut:])


def ldde_from_prob(prob: np.ndarray, x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    distance_x = cosine(x[edges[0]], x[edges[1]])
    log_prob = np.log(np.clip(prob, EPS, None))
    y_tilde = log_prob - log_prob.mean(axis=1, keepdims=True)
    y_tilde = y_tilde / np.clip(y_tilde.std(axis=1, keepdims=True), EPS, None)
    distance_y = cosine(y_tilde[edges[0]], y_tilde[edges[1]])
    return distance_y - distance_x


def hms(prob: np.ndarray, x: np.ndarray, key_edges: np.ndarray, watermark: np.ndarray) -> float:
    bits = (ldde_from_prob(prob, x, key_edges) >= 0).astype(np.uint8)
    return float((bits == watermark).mean())


def accuracy(prob: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        raise ValueError(f"{SLICE} slice contains no test nodes")
    return float((prob.argmax(axis=1)[mask] == labels[mask]).mean())


def balanced_accuracy(prob: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        raise ValueError(f"{SLICE} slice contains no test nodes")
    pred = prob.argmax(axis=1)
    recalls = []
    for label in np.unique(labels[mask]):
        class_mask = mask & (labels == label)
        recalls.append((pred[class_mask] == labels[class_mask]).mean())
    return float(np.mean(recalls))


def method_name_from_probability_key(key: str) -> str:
    return PROBABILITY_NAME_MAP.get(key, key[: -len("_prob")])


def probability_arrays(artifact: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    labels = artifact["y"]
    arrays: dict[str, np.ndarray] = {}
    for key in artifact.files:
        if not key.endswith("_prob"):
            continue
        arr = artifact[key]
        if arr.ndim == 2 and arr.shape[0] == labels.shape[0]:
            arrays[method_name_from_probability_key(key)] = arr
    if not arrays:
        raise ValueError("artifact contains no node-probability arrays ending in '_prob'")
    return arrays


def requested_methods(train_scores_path: Path) -> list[str] | None:
    if not train_scores_path.exists():
        return None
    train_scores = json.loads(train_scores_path.read_text())
    try:
        results = train_scores["experiments"][EXPERIMENT]["results"]
    except KeyError as exc:
        raise ValueError(f"{train_scores_path} does not contain {EXPERIMENT} results") from exc
    return list(results.keys())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/wgle_sta_cora/artifacts.npz")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    artifact = np.load(args.artifact)
    x = artifact["x"]
    y = artifact["y"]
    test_mask = artifact["test_mask"].astype(bool)
    key_edges = normalize_key_edges(artifact["key_edges"])
    watermark = artifact["watermark"].astype(np.uint8)

    test_mask_slice = split_test_mask(y, test_mask)
    key_idx = split_key_indices(len(watermark))
    key_edges_slice = key_edges[:, key_idx]
    watermark_slice = watermark[key_idx]
    methods = probability_arrays(artifact)

    requested = requested_methods(Path(args.train_scores))
    if requested is not None:
        missing = sorted(set(requested) - set(methods))
        if missing:
            raise ValueError(
                "artifact is missing probability arrays for train-scored methods: "
                + ", ".join(missing)
            )
        methods = {name: methods[name] for name in requested}

    if "original_gat" not in methods:
        raise ValueError("artifact must contain original_prob to compute fidelity drop")
    if "independent_gat" not in methods:
        raise ValueError("artifact must contain independent_prob to compute false positives")
    original_acc = accuracy(methods["original_gat"], y, test_mask_slice) * 100.0
    original_balanced_acc = (
        balanced_accuracy(methods["original_gat"], y, test_mask_slice) * 100.0
    )
    original_hms = hms(methods["original_gat"], x, key_edges_slice, watermark_slice)

    independent_hms = hms(methods["independent_gat"], x, key_edges_slice, watermark_slice)
    non_owner_max_hms = max(original_hms, independent_hms)
    false_positive_rate = 100.0 if non_owner_max_hms >= args.threshold else 0.0

    results: dict[str, dict[str, float]] = {}
    for method_name, prob in methods.items():
        method_acc = accuracy(prob, y, test_mask_slice) * 100.0
        method_balanced_acc = balanced_accuracy(prob, y, test_mask_slice) * 100.0
        method_hms = hms(prob, x, key_edges_slice, watermark_slice)
        is_candidate_owner = method_name not in {"original_gat", "independent_gat"}
        results[method_name] = {
            "test_accuracy": method_acc,
            "balanced_test_accuracy": method_balanced_acc,
            "accuracy_drop": original_acc - method_acc,
            "balanced_accuracy_drop": original_balanced_acc - method_balanced_acc,
            "hamming_similarity": method_hms,
            "ownership_hamming_gap": method_hms - non_owner_max_hms
            if is_candidate_owner
            else 0.0,
            "ownership_verification_accuracy": 100.0
            if is_candidate_owner and method_hms >= args.threshold
            else 0.0,
            "false_positive_rate": false_positive_rate
            if is_candidate_owner
            else (100.0 if method_hms >= args.threshold else 0.0),
        }

    scores = {"experiments": {EXPERIMENT: {"results": results}}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
