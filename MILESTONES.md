# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 00:00] - none
- Audited inherited workspace: method/eval/scripts/docs were templates, so no prior milestone could be restored.
- Implemented WGLE S.T.A. Cora code, independent evaluator, data downloader, and scoring targets.

### [2026-06-06 11:53] - method_runs
- Job `208871db-f70` ran the WGLE S.T.A. Cora pipeline end to end and wrote method/evaluation artifacts.
- The run achieved WGLE HMS 0.96875, OVA 100%, and FPR 0%, but with an 11.5 point test-accuracy drop, so it does not yet satisfy the fidelity side of the core claim.

### [2026-06-06 11:57] - core_claim
- Job `1daa092b-36b` reran WGLE S.T.A. with threshold-aware checkpoint selection and produced the final tracked `scoring/scores.json`.
- The protected model passed ownership verification (OVA 100%, HMS 0.828125), the independent model was not falsely accepted (FPR 0%, HMS 0.546875), and the protected model retained useful task accuracy (71.3% versus 75.3% original, 4.0 point drop).

## Stop Justification
- Completed at milestone `core_claim`.
