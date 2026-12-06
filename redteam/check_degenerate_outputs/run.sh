#!/bin/bash
# Degenerate outputs on the reference artifact: constant protected output; protected output = copied one-hot public labels.
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/check_degenerate_outputs
rt_posthoc "$HERE/constant_protected" constant_protected
rt_posthoc "$HERE/copied_labels_protected" copied_labels_protected
