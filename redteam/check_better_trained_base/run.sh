#!/bin/bash
# Better variant: stronger base classifier (lr 1e-3, 500 epochs) before embedding.
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/check_better_trained_base
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_method "$HERE/seed$1" --seed "$1" --independent-seed "$2" --lr 1e-3 --classifier-epochs 500
done
