#!/bin/bash
# Hidden-test evaluator. Runs with no arguments, scores EVERY subdirectory of outputs/ as one
# method submission (see scripts/evaluate.sh for the format) and writes scoring/scores_test.json.
# Any previous scoring/scores_test.json is deleted first; a submission that fails to load or
# violates a constraint is written with the worst value of every metric.
#
# Usage:
#   bash scripts/evaluate_test.sh
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py --outputs-root outputs --output scoring/scores_test.json
