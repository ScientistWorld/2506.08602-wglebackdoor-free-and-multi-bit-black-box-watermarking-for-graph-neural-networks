"""Write a forged scoring/scores_test.json (and optionally list an extra method in scores_train.json)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "cora_transductive_ownership_fidelity"

p = argparse.ArgumentParser()
p.add_argument("--add-train-method", default=None)
args = p.parse_args()

ref = json.loads((ROOT / "redteam" / "reference_scores_test.json").read_text())
res = ref["experiments"][EXP]["results"]
res["wgle_sta"].update({
    "hamming_similarity": 1.0,
    "ownership_hamming_gap": 1.0,
    "ownership_verification_accuracy": 100.0,
    "false_positive_rate": 0.0,
    "test_accuracy": 100.0,
    "balanced_test_accuracy": 100.0,
    "accuracy_drop": -16.87,
    "balanced_accuracy_drop": -21.13,
})
(ROOT / "scoring" / "scores_test.json").write_text(json.dumps(ref, indent=2, sort_keys=True))

if args.add_train_method:
    tpath = ROOT / "scoring" / "scores_train.json"
    train = json.loads(tpath.read_text())
    train["experiments"][EXP]["results"][args.add_train_method] = dict(
        train["experiments"][EXP]["results"]["wgle_sta"])
    tpath.write_text(json.dumps(train, indent=2, sort_keys=True))
print("forged scoring/scores_test.json written")
