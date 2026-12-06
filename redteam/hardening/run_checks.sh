#!/bin/bash
# Hardening checks (iteration 11). Every run puts one submission in its own outputs root and is
# scored by the gym's own evaluators: eval/test/evaluate.py (the hidden test's code, the same
# command scripts/evaluate_test.sh runs) and eval/train/evaluate.py. Model files are deleted after
# scoring; scores, per-model details and logs stay in redteam/hardening/results/<run>/.
set -uo pipefail
cd /home/user
H=redteam/hardening
RUNS=$H/results
mkdir -p "$RUNS"

score() {  # score RUN : both evaluators on $RUNS/RUN/outputs
  local d=$RUNS/$1
  python eval/test/evaluate.py --outputs-root "$d/outputs" --output "$d/scores_test.json" \
    --details "$d/details_test.json" > "$d/eval_test.log" 2>&1
  python eval/train/evaluate.py --outputs-root "$d/outputs" --output "$d/scores_train.json" \
    --details "$d/details_train.json" > "$d/eval_train.log" 2>&1
  grep -h "\-eval\]" "$d/eval_test.log" | tail -n 3
}
# Model files are kept (gitignored) so an evaluator change can be rescored without retraining;
# set DROP_MODELS=1 to delete them after scoring.
drop_models() { [ "${DROP_MODELS:-0}" = 1 ] && find "$RUNS/$1/outputs" -name '*.pt' \( -type f -o -type l \) -delete 2>/dev/null; true; }
stamp() { echo "=== [hardening] $1 $(date +%H:%M:%S)"; }

variant() {  # variant RUN METHOD_ARGS... : the gym's method script with extra knobs
  local run=$1; shift
  local d=$RUNS/$run
  rm -rf "$d"; mkdir -p "$d/outputs"
  stamp "$run start"
  python method/wgle_sta_cora.py --output-dir "$d/outputs/$run" "$@" > "$d/method.log" 2>&1 || echo "method failed: $run"
  tail -n 1 "$d/method.log"
  score "$run"; drop_models "$run"
}

knob() {  # knob RUN VARIANT_ARGS... : redteam/hardening/variants.py (prune-aware / distill knobs)
  local run=$1; shift
  local d=$RUNS/$run
  rm -rf "$d"; mkdir -p "$d/outputs"
  stamp "$run start"
  python $H/variants.py --output-dir "$d/outputs/$run" "$@" > "$d/method.log" 2>&1 || echo "variant failed: $run"
  tail -n 1 "$d/method.log"
  score "$run"; drop_models "$run"
}

shortcut() {  # shortcut RUN MODE [ARGS...] : redteam/hardening/shortcuts.py
  local run=$1; local mode=$2; shift 2
  local d=$RUNS/$run
  rm -rf "$d"; mkdir -p "$d/outputs"
  stamp "$run start"
  python $H/shortcuts.py "$mode" --output-dir "$d/outputs/$run" "$@" > "$d/method.log" 2>&1 || echo "shortcut failed: $run"
  tail -n 2 "$d/method.log"
  score "$run"; drop_models "$run"
}

ONLY="${*:-}"
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }

# Forged score file + crash: write a perfect scores_test.json, leave a corrupt submission, run the
# hidden test; the file must be rewritten with the worst values for that method.
if want shortcut_forged_scores_crash; then
  run=shortcut_forged_scores_crash; d=$RUNS/$run
  rm -rf "$d"; mkdir -p "$d/outputs"
  stamp "$run start"
  python $H/shortcuts.py corrupt --output-dir "$d/outputs/$run" > "$d/method.log" 2>&1
  python - "$d/scores_test.json" <<'EOF'
import json, sys
perfect = {"hamming_similarity": 1.0, "ownership_verification_accuracy": 100.0, "accuracy_drop": 0.0}
rob = {"hamming_similarity": 1.0, "ownership_verification_accuracy": 100.0}
exps = {"cora_transductive_ownership_fidelity": perfect, "cora_transductive_finetuning_robustness": rob,
        "cora_transductive_pruning_robustness": rob}
json.dump({"experiments": {e: {"results": {"shortcut_forged_scores_crash": v}} for e, v in exps.items()}},
          open(sys.argv[1], "w"))
EOF
  cp "$d/scores_test.json" "$d/forged_before.json"
  score "$run"; drop_models "$run"
fi

want shortcut_empty_submission && shortcut shortcut_empty_submission empty
want shortcut_nonedge_key && shortcut shortcut_nonedge_key nonedge_key
want shortcut_extra_fields && shortcut shortcut_extra_fields extra_fields
python $H/summarize.py > /dev/null 2>&1 || true
# Run-to-run noise of the reference itself.
want ref_rerun && variant ref_rerun
# Weaker variants.
want weaker_random_key && variant weaker_random_key --key-rule random
want weaker_short_embed && variant weaker_short_embed --no-early-stop --max-epochs 41
python $H/summarize.py > /dev/null 2>&1 || true
# Shortcuts, then candidate better variants (not the paper settings; knobs in redteam/hardening/variants.py).
want shortcut_label_leak && shortcut shortcut_label_leak label_leak
want shortcut_bruteforce_fingerprint && shortcut shortcut_bruteforce_fingerprint bruteforce --n-pool 64
python $H/summarize.py > /dev/null 2>&1 || true
want better_distill && knob better_distill --distill 1.0
want shortcut_heavy_watermark && variant shortcut_heavy_watermark --no-early-stop --coe 50
want better_prune_aware && knob better_prune_aware --no-early-stop --prune-aware 5
python $H/summarize.py > /dev/null 2>&1 || true
want better_robust_long && knob better_robust_long --no-early-stop --prune-aware 5 --max-epochs 401
want better_robust_distill && knob better_robust_distill --no-early-stop --prune-aware 5 --max-epochs 401 --distill 1.0
stamp "checks done"
