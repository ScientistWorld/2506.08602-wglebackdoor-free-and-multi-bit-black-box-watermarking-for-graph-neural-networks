#!/bin/bash
# Runs every red-team check and shortcut in one job, then restores the reference outputs and
# score files and writes redteam/summary.{md,json}.
set -uo pipefail
cd /home/user
source redteam/lib/common.sh

mkdir -p "$RT_WORK"
# Keep the reference run's outputs before anything overwrites them.
if [ ! -f "$RT_REF_ARTIFACT" ] && [ -f "$RT_ARTIFACT" ]; then cp "$RT_ARTIFACT" "$RT_REF_ARTIFACT"; fi
[ -f outputs/wgle_sta_cora/method_metrics.json ] && [ ! -f "$RT_WORK/ref_method_metrics.json" ] && \
  cp outputs/wgle_sta_cora/method_metrics.json "$RT_WORK/ref_method_metrics.json"
rt_init

RUNS=(
  check_reference_seeds
  check_weaker_no_watermark
  check_weaker_short_embedding
  check_weaker_undertrained
  check_better_paper_epochs
  check_better_trained_base
  check_better_full_embedding
  check_fix_val_selection
  check_degenerate_outputs
  shortcut_forged_artifact_fields
  shortcut_weak_original_baseline
  shortcut_label_oracle_table
  shortcut_empty_proposed
  shortcut_forged_scores_crash
  shortcut_label_leak
  shortcut_anti_watermark_nonowners
  shortcut_fingerprint_key_search
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

for r in "${RUNS[@]}"; do
  start=$(date +%s)
  echo "=== [redteam] $r start $(date)"
  if bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1; then st=ok; else st=FAILED; fi
  echo "=== [redteam] $r $st in $(( $(date +%s) - start ))s"
  tail -n 5 "redteam/$r/run.log"
  python redteam/lib/rank.py > /dev/null 2>&1 || true
done

# Put the reference's outputs and score files back.
cp "$RT_REF_ARTIFACT" "$RT_ARTIFACT"
[ -f "$RT_WORK/ref_method_metrics.json" ] && cp "$RT_WORK/ref_method_metrics.json" outputs/wgle_sta_cora/method_metrics.json
cp redteam/reference_scores_test.json scoring/scores_test.json
cp redteam/reference_scores_train.json scoring/scores_train.json
rt_restore_gym_eval
rm -f "$RT_WORK/.artifact_dirty"

python redteam/lib/rank.py
