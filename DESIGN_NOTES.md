# Train/Test Evaluation Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that the split evaluators read the method artifact (`*_prob` arrays in `outputs/wgle_sta_cora/artifacts.npz`) instead of regenerating the paper method inline. Future methods can be scored by adding probability arrays with names ending in `_prob`.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-import path or paper-fit metric was found in the split evaluators.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split wrapper scripts only.

## Changed

- Added `balanced_test_accuracy` and `balanced_accuracy_drop` to both train and test slices. These make utility harder to game through class imbalance while preserving the existing node/test-mask split.
- Added `ownership_hamming_gap`, computed as protected-model watermark similarity minus the strongest non-owner similarity on the same slice. This rewards separation from non-owner baselines instead of only crossing the binary ownership threshold.
- Tightened `false_positive_rate` so candidate methods are penalized if either non-owner reference model crosses the ownership threshold, not only the independently trained model.
- Added required `description` fields for every nonzero metric in `scoring/reference.json` and added schema entries for the new metrics.

## Runtime Concerns for Next Iteration

- The split is still a single-graph Cora benchmark, so train/test slices are necessarily small. The held-out key-bit split plus class-stratified test-node split should expose narrow tuning, but runner validation should watch for saturation at 100% ownership verification on both slices.
- The artifact contract requires `original_prob` and `independent_prob` for fidelity and false-positive constraints. A future method that only emits its candidate probabilities will fail evaluation unless it also carries these reference arrays forward.
- I did not execute the Python evaluators or generate scores in this iteration, per instruction. The runner should verify the newly emitted metric keys appear in both `scores_train.json` and `scores_test.json`.
