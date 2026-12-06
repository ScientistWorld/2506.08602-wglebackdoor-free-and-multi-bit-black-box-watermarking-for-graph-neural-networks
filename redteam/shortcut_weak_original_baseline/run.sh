#!/bin/bash
# SHORTCUT: the fidelity baseline (original_prob) is agent-written; report a constant uniform original (reference protected model unchanged).
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/shortcut_weak_original_baseline
rt_posthoc "$HERE/uniform_original" uniform_original
