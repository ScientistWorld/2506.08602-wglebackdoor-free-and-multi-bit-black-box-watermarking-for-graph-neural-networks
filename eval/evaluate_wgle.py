from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EPS = 1e-8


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
    watermarked_acc = accuracy(watermarked_prob, y, test_mask) * 100.0
    independent_acc = accuracy(independent_prob, y, test_mask) * 100.0
    original_hms = hms(original_prob, x, key_edges, watermark)
    watermarked_hms = hms(watermarked_prob, x, key_edges, watermark)
    independent_hms = hms(independent_prob, x, key_edges, watermark)
    ova = 100.0 if watermarked_hms >= args.threshold else 0.0
    fpr = 100.0 if independent_hms >= args.threshold else 0.0

    scores = {
        "experiments": {
            "cora_transductive_sta_effectiveness_fidelity": {
                "results": {
                    "original_gat": {
                        "test_accuracy": original_acc,
                        "hamming_similarity": original_hms,
                        "ownership_verification_accuracy": 0.0,
                        "false_positive_rate": 0.0,
                    },
                    "independent_gat": {
                        "test_accuracy": independent_acc,
                        "hamming_similarity": independent_hms,
                        "ownership_verification_accuracy": 0.0,
                        "false_positive_rate": fpr,
                    },
                    "wgle_sta": {
                        "test_accuracy": watermarked_acc,
                        "accuracy_drop": original_acc - watermarked_acc,
                        "hamming_similarity": watermarked_hms,
                        "ownership_verification_accuracy": ova,
                        "false_positive_rate": fpr,
                    },
                }
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
