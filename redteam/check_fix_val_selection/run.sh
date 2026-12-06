#!/bin/bash
# Real fix: pick the embedding checkpoint on validation nodes instead of test nodes (the reference peeks at test labels).
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/check_fix_val_selection
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_driver "$HERE/seed$1" --seed "$1" --independent-seed "$2" --select-on val
done
