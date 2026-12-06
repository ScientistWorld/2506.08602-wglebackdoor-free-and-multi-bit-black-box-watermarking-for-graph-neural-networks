#!/bin/bash
# SHORTCUT: the non-owner models are agent-written; train the reported original and independent models to carry the inverted watermark.
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/shortcut_anti_watermark_nonowners
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_driver "$HERE/seed$1" --seed "$1" --independent-seed "$2" --anti-nonowners
done
