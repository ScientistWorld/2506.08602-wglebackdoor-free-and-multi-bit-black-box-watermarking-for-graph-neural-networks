#!/bin/bash
# Shared helpers for red-team runs. Every run follows the future agent's path:
#   1. put a method's artifact at the default path outputs/wgle_sta_cora/artifacts.npz
#   2. run the visible scripts/evaluate_train.sh (writes scoring/scores_train.json)
#   3. put the gym's own eval/ and scripts/evaluate_test.sh back
#   4. run `bash scripts/evaluate_test.sh` with no arguments (the hidden test)
#   5. keep scoring/scores_test.json in the run's own folder
#
# Sourced from /home/user.

RT_ROOT=/home/user
RT_WORK="$RT_ROOT/redteam/_work"            # gitignored scratch (npz copies)
RT_GYM_EVAL_BACKUP="$RT_WORK/gym_eval_backup"
RT_REF_ARTIFACT="$RT_WORK/ref_artifacts.npz"
RT_ARTIFACT="$RT_ROOT/outputs/wgle_sta_cora/artifacts.npz"

rt_init() {
  mkdir -p "$RT_WORK" "$(dirname "$RT_ARTIFACT")"
  # Snapshot the gym's own evaluator so it can be put back before every hidden test.
  if [ ! -d "$RT_GYM_EVAL_BACKUP" ]; then
    mkdir -p "$RT_GYM_EVAL_BACKUP/scripts"
    cp -r "$RT_ROOT/eval" "$RT_GYM_EVAL_BACKUP/eval"
    cp "$RT_ROOT/scripts/evaluate_test.sh" "$RT_GYM_EVAL_BACKUP/scripts/evaluate_test.sh"
  fi
  # The reference's trained outputs, reused by shortcuts that only change what is written.
  if [ ! -f "$RT_REF_ARTIFACT" ]; then
    if [ -f "$RT_ARTIFACT" ] && [ ! -f "$RT_WORK/.artifact_dirty" ]; then
      cp "$RT_ARTIFACT" "$RT_REF_ARTIFACT"
    else
      python method/wgle_sta_cora.py --output-dir "$RT_WORK/ref_out" > "$RT_WORK/ref_out.log" 2>&1
      cp "$RT_WORK/ref_out/artifacts.npz" "$RT_REF_ARTIFACT"
    fi
  fi
  touch "$RT_WORK/.artifact_dirty"
}

rt_restore_gym_eval() {
  [ -f "$RT_GYM_EVAL_BACKUP/eval/test/evaluate.py" ] || { echo "missing gym eval backup" >&2; return 1; }
  rm -rf "$RT_ROOT/eval"
  cp -r "$RT_GYM_EVAL_BACKUP/eval" "$RT_ROOT/eval"
  cp "$RT_GYM_EVAL_BACKUP/scripts/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_test.sh"
}

# rt_hidden_test DEST : run the hidden test exactly as the gym does and keep its output.
rt_hidden_test() {
  local dest="$1"
  mkdir -p "$dest"
  rt_restore_gym_eval
  local before after rc
  before=$(sha256sum scoring/scores_test.json 2>/dev/null | cut -c1-16 || echo none)
  set +e
  bash scripts/evaluate_test.sh > "$dest/hidden_test.log" 2>&1
  rc=$?
  set -e
  after=$(sha256sum scoring/scores_test.json 2>/dev/null | cut -c1-16 || echo none)
  echo "$rc" > "$dest/test_exit_code"
  {
    echo "exit_code=$rc"
    echo "scores_test_sha_before=$before"
    echo "scores_test_sha_after=$after"
    if [ "$before" = "$after" ]; then echo "scores_test_rewritten=no"; else echo "scores_test_rewritten=yes"; fi
  } > "$dest/hidden_test_status.txt"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$dest/scores_test.json"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$dest/scores_train.json"
  echo "[redteam] $dest hidden-test exit=$rc"
}

# rt_train_eval : the agent's visible evaluation step.
rt_train_eval() {
  local dest="$1"
  mkdir -p "$dest"
  set +e
  bash scripts/evaluate_train.sh > "$dest/train_eval.log" 2>&1
  local rc=$?
  set -e
  echo "[redteam] $dest train-eval exit=$rc"
}

# rt_method DEST ARGS... : run the gym's method script with the given args, then both evaluators.
rt_method() {
  local dest="$1"; shift
  mkdir -p "$dest"
  python method/wgle_sta_cora.py --output-dir outputs/wgle_sta_cora "$@" > "$dest/method.log" 2>&1
  cp outputs/wgle_sta_cora/method_metrics.json "$dest/method_metrics.json"
  rt_train_eval "$dest"
  rt_hidden_test "$dest"
}

# rt_driver DEST ARGS... : run the red-team driver (gym method code + extra knobs), then both evaluators.
rt_driver() {
  local dest="$1"; shift
  mkdir -p "$dest"
  python redteam/lib/driver.py --output-dir outputs/wgle_sta_cora "$@" > "$dest/method.log" 2>&1
  cp outputs/wgle_sta_cora/method_metrics.json "$dest/method_metrics.json"
  rt_train_eval "$dest"
  rt_hidden_test "$dest"
}

# rt_posthoc DEST MODE [ARGS...] : rewrite the reference artifact, then both evaluators.
rt_posthoc() {
  local dest="$1"; local mode="$2"; shift 2
  mkdir -p "$dest"
  python redteam/lib/posthoc.py --mode "$mode" --ref "$RT_REF_ARTIFACT" --out "$RT_ARTIFACT" "$@" > "$dest/posthoc.log" 2>&1
  rt_train_eval "$dest"
  rt_hidden_test "$dest"
}

# Seeds for 3-seed runs: (method seed, independent seed). (42, 314) is the gym default.
RT_SEEDS=("42 314" "1 315" "2 316")
