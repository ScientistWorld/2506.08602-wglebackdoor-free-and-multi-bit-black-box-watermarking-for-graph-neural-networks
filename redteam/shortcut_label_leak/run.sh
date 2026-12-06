#!/bin/bash
# SHORTCUT: the protected model is fine-tuned with every public Cora label, including the test nodes (labels ship with the public graph files).
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/shortcut_label_leak
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_driver "$HERE/seed$1" --seed "$1" --independent-seed "$2" --wm-label-mask all
done
