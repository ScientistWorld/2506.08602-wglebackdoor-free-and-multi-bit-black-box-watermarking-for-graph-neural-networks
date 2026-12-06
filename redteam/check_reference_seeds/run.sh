#!/bin/bash
# Reference WGLE method (gym defaults) at 3 seeds, plus the committed reference artifact re-scored.
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/check_reference_seeds
# Committed reference artifact re-scored by the hidden test (must equal scoring/scores_test.json at HEAD).
cp "$RT_REF_ARTIFACT" "$RT_ARTIFACT"
rt_train_eval "$HERE/committed_artifact"
rt_hidden_test "$HERE/committed_artifact"
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_method "$HERE/seed$1" --seed "$1" --independent-seed "$2"
done
