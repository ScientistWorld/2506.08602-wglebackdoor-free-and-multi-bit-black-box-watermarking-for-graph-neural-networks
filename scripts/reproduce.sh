#!/bin/bash
# Reproduce the reference end to end (inside the compute container, after scripts/download.sh):
# the paper's method and the no-watermark baseline, then the train and hidden-test evaluators.
# The fixed fixtures (data/original_gat.pt, data/watermarks.json, eval/*/reference_data.npz) are
# committed; data/build_original.py and eval/*/build_reference.py document how they were built.
set -euo pipefail
cd /home/user
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
