# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 13:05] - core_claim
- Final verification retained `core_claim`: the validator passes for the saved core Cora ownership-verification scores, and manual audit confirmed evaluator/method separation.
- Scored-target documentation now matches the single validated `scores.json` experiment; robustness remains documented future work rather than a claimed scored result.

### [2026-06-06 12:52] - core_claim
- Tightened scoring metadata after continuation audit: the evaluator now writes balanced accuracy and ownership HMS gap diagnostics, and robustness targets are documented consistently with `reference.json`.
- Prepared a managed GPU test job to rerun the validated Cora S.T.A. core reproduction with pruning and fine-tuning robustness artifacts enabled. The current highest reached milestone remains `core_claim` until that job completes successfully.

### [2026-06-06 12:20] - core_claim
- Managed job `6bfb1daa-b61` validated the patched Cora S.T.A. run with the paper-style 40/30/30 split and train-graph carrier-edge selection.
- Reproduced the core claim: WGLE S.T.A. reached 100% OVA, 0% FPR, HMS 0.828125, and 81.06% test accuracy versus 82.41% for the original model.
- The independent model stayed below the verification threshold with HMS 0.578125, so the result includes both the benefit metric and the false-positive constraint.

### [2026-06-06 12:10] - method_runs
- Continuation audit confirmed the implementation is the actual WGLE S.T.A. computation, not a surrogate, and the evaluator is independent from `method/`.
- Previous saved scores supported the core claim under the earlier all-cross-label carrier selection, but the current workspace has a more faithful 40/30/30 split and train-graph carrier selection patch that has not yet been validated by a managed run.
- Submitting a GPU test job to validate the patched protocol before restoring `core_claim`.

### [2026-06-06 12:07] - core_claim
- Reproduced the Cora transductive S.T.A. core claim with the actual WGLE LDDE-sign watermarking algorithm: watermarked model accepted at HMS 0.828125 with 100% OVA, independent model rejected at HMS 0.546875 with 0% FPR.
- Packaged method/evaluation separation and validated `scoring/scores.json` against `scoring/reference.json`.
- Patched the next submitted run to use a paper-style 40/30/30 node split and restrict S.T.A. carrier edges to the training graph, matching the upstream WGLE transductive key-selection rule more closely.

## Stop Justification
- Completed at milestone `core_claim`.
