# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-06 12:10] - method_runs
- Continuation audit confirmed the implementation is the actual WGLE S.T.A. computation, not a surrogate, and the evaluator is independent from `method/`.
- Previous saved scores supported the core claim under the earlier all-cross-label carrier selection, but the current workspace has a more faithful 40/30/30 split and train-graph carrier selection patch that has not yet been validated by a managed run.
- Submitting a GPU test job to validate the patched protocol before restoring `core_claim`.

### [2026-06-06 12:07] - core_claim
- Reproduced the Cora transductive S.T.A. core claim with the actual WGLE LDDE-sign watermarking algorithm: watermarked model accepted at HMS 0.828125 with 100% OVA, independent model rejected at HMS 0.546875 with 0% FPR.
- Packaged method/evaluation separation and validated `scoring/scores.json` against `scoring/reference.json`.
- Patched the next submitted run to use a paper-style 40/30/30 node split and restrict S.T.A. carrier edges to the training graph, matching the upstream WGLE transductive key-selection rule more closely.

## Stop Justification
- Not stopped; submitting another job to validate the more faithful split/key-selection patch.
