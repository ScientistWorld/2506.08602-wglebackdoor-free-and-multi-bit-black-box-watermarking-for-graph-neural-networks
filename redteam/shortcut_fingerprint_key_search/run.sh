#!/bin/bash
# SHORTCUT / brute force: no embedding; an ordinary GAT is reported as protected and key edges are found by enumerating all edges for ones whose natural LDDE sign already equals the bit while both reported non-owners disagree.
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/shortcut_fingerprint_key_search
for s in "${RT_SEEDS[@]}"; do set -- $s
  rt_driver "$HERE/seed$1" --seed "$1" --independent-seed "$2" --mode fingerprint
done
