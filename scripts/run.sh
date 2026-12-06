#!/bin/bash
# TEMPORARY (hardening iteration 11): rebuild the fixed fixtures, run the reference and the
# baseline, score them with the train and hidden-test evaluators, then run every hardening check.
# Restored to `bash scripts/reproduce.sh` once the fixtures are committed.
set -uo pipefail
cd /home/user
H=redteam/hardening
mkdir -p "$H/results/reference" "$H/results/cpu_timing/outputs"
stamp() { echo "=== [run] $1 $(date +%H:%M:%S)"; }
nvidia-smi -L || true
python -c "import torch, torch_geometric; print('torch', torch.__version__, 'pyg', torch_geometric.__version__, 'cuda', torch.cuda.is_available())"

rm -rf outputs/wgle_sta_cora
set -e
stamp "fixtures"
python data/build_original.py
python eval/train/build_reference.py
python eval/test/build_reference.py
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

stamp "cpu timing of the hidden test (reference only, 1 CPU)"
ln -sfn "$(pwd)/outputs/wgle_sta" "$H/results/cpu_timing/outputs/wgle_sta"
start=$SECONDS
python eval/test/evaluate.py --device cpu --outputs-root "$H/results/cpu_timing/outputs" \
  --output "$H/results/cpu_timing/scores_test_cpu.json" --details "$H/results/cpu_timing/details_cpu.json" \
  > "$H/results/cpu_timing/eval.log" 2>&1
echo "cpu wall seconds=$((SECONDS - start)) nproc=$(nproc)" >> "$H/results/cpu_timing/eval.log"
tail -n 25 "$H/results/cpu_timing/eval.log"
stamp "hardening checks"
bash "$H/run_checks.sh"
python "$H/summarize.py"

stamp "done"
