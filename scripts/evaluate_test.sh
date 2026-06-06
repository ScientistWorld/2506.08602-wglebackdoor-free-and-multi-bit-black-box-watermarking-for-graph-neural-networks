#!/bin/bash
# Held-out test-slice evaluator for the anti-shortcut gym split.
#
# Mirrors scripts/evaluate.sh's artifact contract:
#   bash scripts/evaluate_test.sh [outputs/wgle_sta_cora/artifacts.npz]
#
# This script reads method outputs and writes scoring/scores_test.json. If the
# train-slice score file exists, it scores exactly the same method entries.

set -euo pipefail

cd /home/user

mkdir -p scoring

artifact="${1:-outputs/wgle_sta_cora/artifacts.npz}"
train_scores="${SCORES_TRAIN_JSON:-scoring/scores_train.json}"
python eval/test/evaluate.py \
  --artifact "$artifact" \
  --train-scores "$train_scores" \
  --output scoring/scores_test.json
