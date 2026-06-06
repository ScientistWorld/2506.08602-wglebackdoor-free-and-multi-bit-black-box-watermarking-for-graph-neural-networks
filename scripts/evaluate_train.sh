#!/bin/bash
# Visible train-slice evaluator for the anti-shortcut gym split.
#
# Mirrors scripts/evaluate.sh's artifact contract:
#   bash scripts/evaluate_train.sh [outputs/wgle_sta_cora/artifacts.npz]
#
# This script reads method outputs and writes scoring/scores_train.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

artifact="${1:-outputs/wgle_sta_cora/artifacts.npz}"
python eval/train/evaluate.py --artifact "$artifact" --output scoring/scores_train.json
