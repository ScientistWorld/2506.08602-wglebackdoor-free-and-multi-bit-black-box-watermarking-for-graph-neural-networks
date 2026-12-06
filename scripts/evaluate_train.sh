#!/bin/bash
# Visible train-side evaluator. Scores EVERY subdirectory of outputs/ as one method submission
# (see scripts/evaluate.sh for the format) and writes scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --outputs-root outputs --output scoring/scores_train.json
