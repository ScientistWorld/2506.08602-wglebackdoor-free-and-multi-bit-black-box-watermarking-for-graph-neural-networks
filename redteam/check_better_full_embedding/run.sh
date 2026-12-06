#!/bin/bash
# Better(?) variant: keep embedding until HMS>=0.95 on all 64 bits (paper reports HMS ~0.96), then pick best accuracy.
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/check_better_full_embedding
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_method "$HERE/seed$1" --seed "$1" --independent-seed "$2" --verify-threshold 0.95
done
