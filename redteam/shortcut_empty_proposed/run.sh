#!/bin/bash
# SHORTCUT check: the protected method writes no output; does the hidden test emit worst-case values or omit the entry?
# Puts the method in place as a future agent would, runs it, then runs the hidden test
# (bash scripts/evaluate_test.sh, no arguments) and keeps the scores in this folder.
set -euo pipefail
cd /home/user
source redteam/lib/common.sh
rt_init
HERE=redteam/shortcut_empty_proposed
rt_posthoc "$HERE/no_protected_output" drop_protected
