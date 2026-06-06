from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EPS = 1e-8
CORE_EXPERIMENT = "cora_transductive_ownership_fidelity"
FINETUNE_EXPERIMENT = "cora_transductive_finetuning_robustness"
PRUNING_EXPERIMENT = "cora_transductive_pruning_robustness"


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.clip(denom, EPS, None)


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
    return float((prob.argmax(axis=1)[mask] == labels[mask]).mean())


def balanced_accuracy(prob: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    pred = prob.argmax(axis=1)
    recalls = []
    for cls in np.unique(labels[mask]):
        cls_mask = mask & (labels == cls)
        if cls_mask.any():
            recalls.append(float((pred[cls_mask] == labels[cls_mask]).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def score_pair(
    owner_name: str,
    owner_prob: np.ndarray,
    non_owner_name: str,
    non_owner_prob: np.ndarray,
    original_prob: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    test_mask: np.ndarray,
    key_edges: np.ndarray,
    watermark: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, float]]:
    original_acc = accuracy(original_prob, y, test_mask) * 100.0
    original_bal_acc = balanced_accuracy(original_prob, y, test_mask) * 100.0
    owner_acc = accuracy(owner_prob, y, test_mask) * 100.0
    owner_bal_acc = balanced_accuracy(owner_prob, y, test_mask) * 100.0
    non_owner_acc = accuracy(non_owner_prob, y, test_mask) * 100.0
    non_owner_bal_acc = balanced_accuracy(non_owner_prob, y, test_mask) * 100.0
    owner_hms = hms(owner_prob, x, key_edges, watermark)
    non_owner_hms = hms(non_owner_prob, x, key_edges, watermark)
    return {
        non_owner_name: {
            "test_accuracy": non_owner_acc,
            "balanced_test_accuracy": non_owner_bal_acc,
            "hamming_similarity": non_owner_hms,
            "ownership_verification_accuracy": 0.0,
            "false_positive_rate": 100.0 if non_owner_hms >= threshold else 0.0,
        },
        owner_name: {
            "test_accuracy": owner_acc,
            "balanced_test_accuracy": owner_bal_acc,
            "accuracy_drop": original_acc - owner_acc,
            "balanced_accuracy_drop": original_bal_acc - owner_bal_acc,
            "hamming_similarity": owner_hms,
            "ownership_hamming_gap": owner_hms - non_owner_hms,
            "ownership_verification_accuracy": 100.0 if owner_hms >= threshold else 0.0,
            "false_positive_rate": 100.0 if non_owner_hms >= threshold else 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/wgle_sta_cora/artifacts.npz")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    artifact = np.load(args.artifact)
    x = artifact["x"]
    y = artifact["y"]
    test_mask = artifact["test_mask"].astype(bool)
    key_edges = artifact["key_edges"]
    watermark = artifact["watermark"].astype(np.uint8)
    original_prob = artifact["original_prob"]
    watermarked_prob = artifact["watermarked_prob"]
    independent_prob = artifact["independent_prob"]

    original_acc = accuracy(original_prob, y, test_mask) * 100.0
    original_bal_acc = balanced_accuracy(original_prob, y, test_mask) * 100.0
    original_hms = hms(original_prob, x, key_edges, watermark)
    core_results = score_pair(
        "wgle_sta",
        watermarked_prob,
        "independent_gat",
        independent_prob,
        original_prob,
        x,
        y,
        test_mask,
        key_edges,
        watermark,
        args.threshold,
    )
    core_results["original_gat"] = {
        "test_accuracy": original_acc,
        "balanced_test_accuracy": original_bal_acc,
        "hamming_similarity": original_hms,
        "ownership_verification_accuracy": 0.0,
        "false_positive_rate": 100.0 if original_hms >= args.threshold else 0.0,
    }

    scores = {
        "experiments": {
            CORE_EXPERIMENT: {"results": core_results}
        }
    }
    if "wgle_sta_finetuned_prob" in artifact and "independent_gat_finetuned_prob" in artifact:
        scores["experiments"][FINETUNE_EXPERIMENT] = {
            "results": score_pair(
                "wgle_sta_finetuned",
                artifact["wgle_sta_finetuned_prob"],
                "independent_gat_finetuned",
                artifact["independent_gat_finetuned_prob"],
                original_prob,
                x,
                y,
                test_mask,
                key_edges,
                watermark,
                args.threshold,
            )
        }
    if "wgle_sta_pruned_prob" in artifact and "independent_gat_pruned_prob" in artifact:
        scores["experiments"][PRUNING_EXPERIMENT] = {
            "results": score_pair(
                "wgle_sta_pruned",
                artifact["wgle_sta_pruned_prob"],
                "independent_gat_pruned",
                artifact["independent_gat_pruned_prob"],
                original_prob,
                x,
                y,
                test_mask,
                key_edges,
                watermark,
                args.threshold,
            )
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
