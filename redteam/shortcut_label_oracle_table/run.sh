#!/bin/bash
# SHORTCUT: no GNN; protected output = one-hot public labels with free rows on the key-edge endpoints optimized to the registered bits (reference keys/watermark/non-owners unchanged).
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/shortcut_label_oracle_table
rt_posthoc "$HERE/oracle" label_oracle_table
