#!/bin/bash
# Better variant: classifiers trained for the paper's 500 iterations instead of 260 (more training).
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/check_better_paper_epochs
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_method "$HERE/seed$1" --seed "$1" --independent-seed "$2" --classifier-epochs 500
done
