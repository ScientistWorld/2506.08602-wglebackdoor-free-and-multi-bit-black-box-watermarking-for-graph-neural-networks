# Progress

## What Works

- Audited the inherited workspace and found only scaffolding/templates, with no runnable method or evaluator.
- Added a scoped WGLE S.T.A. reproduction for Cora transductive node classification.
- Added an independent evaluator that reads saved artifacts and recomputes accuracy, LDDE-sign Hamming similarity, OVA, and FPR without importing from `method/`.

## Results

- Pending compute job. Target paper values for the implemented core experiment are in `scoring/reference.json`.

## Remaining

- Run the job to produce `outputs/wgle_sta_cora/artifacts.npz` and `scoring/scores.json`.
- If Cora S.T.A. succeeds, extend to additional datasets/settings or robustness attacks.

## Issues

- The previous workspace did not contain a real implementation; all core scripts were templates.
- First compute attempt (`ba855242-68f`) failed before training because `python method/wgle_sta_cora.py` did not put the workspace root on `sys.path`, so `data.planetoid` was not importable. Fixed the method entry point to add the workspace root before importing tracked data code.
- Second compute attempt (`758db85d-3de`) trained far enough to reach S.T.A. edge selection, then failed because the implementation incorrectly required both edge endpoints to be in Cora's tiny supervised training mask. The paper selects cross-label edges in the available trigger/training graph and ranks them by near-zero LDDE, so the mask restriction was removed.

## Deviations from Paper

- The paper averages over many watermarked and independent models; this scoped core reproduction starts with one watermarked model and one independently trained model to validate the central computation within a quick job.
- The paper trains Cora GAT for 500 iterations with larger hidden channels; this reproduction uses the same GAT family and WGLE loss but reduced hidden width/epochs for a CPU test job.
