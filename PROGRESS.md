# Progress

> **Iteration 11 (hardening):** the evaluation interface, fixtures and reference changed; see `HARDENING.md` for the current gym and `briefing/evaluation.md` for the submission format. Entries below describe earlier iterations.

## What Works

- Continuation audit confirmed the method implementation is an actual WGLE S.T.A. reproduction rather than a surrogate: it computes LDDE, selects cross-label near-zero LDDE carrier edges, embeds a random multi-bit sign string through task-plus-watermark fine-tuning, and extracts the watermark from black-box posterior outputs.
- Continuation audit confirmed `eval/` reads saved artifacts and recomputes metrics independently from `method/`.
- Audited the inherited workspace and found only scaffolding/templates, with no runnable method or evaluator.
- Added a scoped WGLE S.T.A. reproduction for Cora transductive node classification.
- Added an independent evaluator that reads saved artifacts and recomputes accuracy, LDDE-sign Hamming similarity, OVA, and FPR without importing from `method/`.

## Results

- Job `208871db-f70` executed the WGLE S.T.A. Cora method end to end. It selected 1,011 cross-label candidate edges, embedded a 64-bit LDDE-sign watermark, and wrote `outputs/wgle_sta_cora/artifacts.npz` plus `scoring/scores.json`.
- Current reproduced scores: original GAT test accuracy 75.3%, independent GAT test accuracy 77.0%, independent HMS 0.546875, WGLE S.T.A. HMS 0.96875, OVA 100%, FPR 0%, watermarked test accuracy 63.8%.
- This reaches `method_runs`, but not yet `core_claim`, because the saved checkpoint has an 11.5 point accuracy drop. The training log showed threshold-satisfying earlier epochs with better fidelity, so checkpoint selection was changed to prioritize the best-accuracy model once HMS exceeds the verification threshold.
- After inspecting `validate.py --compare`, added an explicit `independent_gat` reference row and fixed the evaluator so `original_gat` reports HMS from the original model outputs rather than the independent model outputs.
- Job `1daa092b-36b` reran the method after that fix and reached `core_claim`: original GAT TAC 75.3%, independent GAT TAC 77.0%, original HMS 0.515625, independent HMS 0.546875, WGLE S.T.A. TAC 71.3%, WGLE HMS 0.828125, OVA 100%, FPR 0%, accuracy drop 4.0 points.
- Continuation audit job `e90a8fe5-6e2` reran `scripts/evaluate.sh` and `python validate.py --compare` inside the managed container. It completed with exit code 0 and reproduced the same scores: WGLE OVA 100%, FPR 0%, HMS 0.828125, TAC 71.3%, accuracy drop 4.0 points. All structure checks passed.
- Current turn patched a faithfulness gap before the next submission: `data/planetoid.py` now creates the paper-style 40/30/30 node split, and `method/wgle_sta_cora.py` now restricts transductive S.T.A. watermark-key candidates to cross-label edges with both endpoints in the training graph, matching the released WGLE key-selection rule. The saved scores still reflect job `1daa092b-36b` until the new job completes.
- Continuation reset starts from `method_runs`; the next submitted job will decide whether the patched, more faithful protocol restores `core_claim`.
- Job `6bfb1daa-b61` completed the patched run successfully. With 205 train-graph cross-label candidate edges and a 64-bit watermark, WGLE S.T.A. reached HMS 0.828125, OVA 100%, FPR 0%, and 81.06% test accuracy. The original model reached 82.41% and the independent model reached 84.38% with HMS 0.578125, below the 0.75 verification threshold. This restores `core_claim` under the faithful split/key-selection protocol.

## Remaining

- Higher milestones would require reproducing more of the paper's matrix: additional datasets, GNN architectures, S.T.M., or robustness attacks.
- The current environment is scoped to the Cora/GAT S.T.A. setting.
- Optional robustness code paths and paper reference numbers are present, but pruning and fine-tuning attack scores are not part of the current `scores.json` and have not been used to claim a higher milestone.

## Issues

- A login-node loader sanity check could not run because the bare Python environment lacks `numpy`; this is expected outside the managed container overlay and will be validated by the submitted job instead.
- During continuation audit, `scripts/evaluate.sh` could not run in the bare login-node Python because `numpy` is not installed there. This is expected outside the managed container because `environment/setup.sh` installs the required packages into the container overlay. CPU audit job `e90a8fe5-6e2` verified the standalone evaluator in the packaged runtime.
- The previous workspace did not contain a real implementation; all core scripts were templates.
- First compute attempt (`ba855242-68f`) failed before training because `python method/wgle_sta_cora.py` did not put the workspace root on `sys.path`, so `data.planetoid` was not importable. Fixed the method entry point to add the workspace root before importing tracked data code.
- Second compute attempt (`758db85d-3de`) trained far enough to reach S.T.A. edge selection, then failed because the implementation incorrectly required both edge endpoints to be in Cora's tiny supervised training mask. The paper selects cross-label edges in the available trigger/training graph and ranks them by near-zero LDDE, so the mask restriction was removed.

## Deviations from Paper

- The paper averages over many watermarked and independent models; this scoped core reproduction starts with one watermarked model and one independently trained model to validate the central computation within a quick job.
- The paper uses CitationFull Cora_ML through PyG in the released code; this reproduction uses the smaller public Planetoid Cora files to keep downloads minimal, while preserving the paper's 40/30/30 split, GAT-family model, S.T.A. edge-selection rule, LDDE loss, and black-box extraction.
- The paper trains Cora GAT for 500 iterations with larger hidden channels; this reproduction uses the same GAT family and WGLE loss but reduced hidden width/epochs for a quick managed job.
- Optional robustness code paths are present for 200-epoch adversary-graph fine-tuning and 70% pruning attack artifacts, but they have not been validated by a managed job and are not part of the claimed `core_claim` score.
