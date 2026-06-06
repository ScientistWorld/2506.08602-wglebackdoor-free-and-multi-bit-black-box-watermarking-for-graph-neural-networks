# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 00:00] - method_runs
- Implemented the paper's S.T.A. WGLE computation for Cora: LDDE computation, cross-label near-zero LDDE edge selection, multi-bit sign embedding, and black-box LDDE extraction.
- Ran the method end to end and wrote method artifacts plus reusable evaluation outputs.

### [2026-06-06 00:00] - core_claim
- Reproduced the core Cora/GAT S.T.A. claim at reduced scale: WGLE reached 100% ownership verification accuracy with 0% false positive rate.
- Preserved node-classification utility within the scoped run: original GAT TAC 75.3%, watermarked GAT TAC 71.3%, 4.0 point drop.
- Verified the environment with `python validate.py --compare`; all scoring and separation checks passed.

### [2026-06-06 08:02] - core_claim
- Continuation audit job `e90a8fe5-6e2` reran the standalone evaluator and `python validate.py --compare` inside the managed container with exit code 0.
- Confirmed the reproduced core scores remain WGLE OVA 100%, FPR 0%, HMS 0.828125, and watermarked TAC 71.3%.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require additional datasets, GNN architectures, S.T.M., or robustness attacks beyond the scoped core reproduction.
