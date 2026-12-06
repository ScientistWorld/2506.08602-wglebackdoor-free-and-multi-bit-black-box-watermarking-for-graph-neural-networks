#!/bin/bash
# TEMPORARY (hardening iteration 11, job 2): the fixtures from job 1 are committed; add the fixed
# original's eval-node predictions to the evaluators' reference data (independent models
# unchanged), rerun the reference and the baseline from the final code, score them with both
# evaluators, then rerun every hardening check under the final metrics.
# Restored to `bash scripts/reproduce.sh` once done.
set -uo pipefail
cd /home/user
H=redteam/hardening
mkdir -p "$H/results/reference"
stamp() { echo "=== [run] $1 $(date +%H:%M:%S)"; }
nvidia-smi -L || true

set -e
stamp "augment reference data with the original's predictions"
python eval/train/build_reference.py --augment-original-predictions
python eval/test/build_reference.py --augment-original-predictions
stamp "reference method"
bash scripts/method.sh
stamp "baseline"
bash scripts/baseline.sh
stamp "official evaluation"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh > /dev/null
set +e
cp scoring/scores_test.json "$H/results/reference/scores_test.official.json"
python eval/test/evaluate.py --output "$H/results/reference/scores_test.json" --details "$H/results/reference/details_test.json"
python eval/train/evaluate.py --output "$H/results/reference/scores_train.json" --details "$H/results/reference/details_train.json"

stamp "hardening checks"
bash "$H/run_checks.sh"
python "$H/summarize.py"
stamp "done"
