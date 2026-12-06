# Overview

- **Paper ID:** 2506.08602
- **Title:** WGLE: Backdoor-free and Multi-bit Black-box Watermarking for Graph Neural Networks
- **Domain:** Graph Neural Networks / Model Ownership Verification
- **TL;DR:** WGLE embeds multi-bit ownership identifiers into GNN prediction relationships on graph edges, enabling black-box verification without backdoor triggers.

## Short Summary

The paper addresses ownership verification for node-level GNNs under black-box access. Existing watermarking methods typically rely on backdoor behavior, while fingerprinting methods can be costly and collision-prone. WGLE uses edge-level relational leakage, measured by LDDE, as the carrier for a multi-bit watermark. The paper reports perfect ownership verification with zero false positives across its main benchmarks while keeping task accuracy close to the original model.

## Key Results

- Main effectiveness target: 100% OVA and 0% FPR across reported datasets/settings.
- Core fidelity target on Cora transductive S.T.A.: protected-model TAC 78.67% versus original TAC 82.14%.
- Multi-bit verification uses HMS threshold 0.75 for a 64-bit identifier.

## Reproduction Status

- Reproduced the Cora/GAT S.T.A. core claim at reduced training scale.
- Final reproduced WGLE result: OVA 100%, FPR 0%, HMS 0.828125, TAC 81.06%.
- Final reproduced original GAT TAC: 82.41%, so the WGLE accuracy drop is 1.35 points.

---

# Problem Definition

## Research Question

How can ownership of a node-classification GNN be verified through black-box API access while preserving the model's normal task behavior, avoiding exploitable trigger/backdoor behavior, and allowing many distinct owner identifiers to be checked with the same public graph query?

## Why It Matters

GNNs are deployed in settings where model theft or unauthorized resale is plausible, but white-box inspection is often unavailable. A good verification benchmark should distinguish copied models from independently trained models without creating an attack surface or requiring one trigger graph per protected model.

## Success Criteria

A successful system has high ownership verification accuracy for protected copies, zero or near-zero false positive rate for independently trained models, high normal node-classification accuracy, and support for multi-bit owner identifiers under a fixed verification graph.

---

# Paper's Method

## Key Contribution

WGLE is a black-box GNN watermarking method that encodes a multi-bit identifier in relationships between connected node predictions rather than in a backdoor misclassification behavior.

## Approach

For each edge, WGLE computes Layer-wise Distance Difference on an Edge (LDDE): cosine similarity between transformed posterior prediction vectors minus cosine similarity between node feature vectors. In the training-graph-available setting, it selects edges that connect nodes with different labels and whose original LDDE values are closest to zero. A random bit string is embedded by fine-tuning the original GNN with the normal cross-entropy task loss plus a binary cross-entropy loss that pushes selected LDDE signs positive for bit 1 and negative for bit 0. Verification queries the suspect model on the trigger graph, recomputes selected-edge LDDE signs, and compares the extracted bit string to registered watermarks with Hamming similarity.

## Main Claims

The primary claim is that WGLE verifies ownership with high OVA and zero FPR while preserving node-classification accuracy. Secondary claims are that the watermark is backdoor-free, supports multi-bit identifiers with one trigger graph, and is robust to several post-processing attacks.

---

# Evaluation

## Metrics

- **Test Accuracy (TAC)**: node-classification accuracy on the held-out test nodes. Higher is better.
- **Hamming Similarity (HMS)**: fraction of recovered identifier bits matching the registered identifier. Higher is better for protected models; independently trained models should stay near chance.
- **Ownership Verification Accuracy (OVA)**: percentage of protected models whose recovered identifier similarity exceeds the verification threshold. Higher is better.
- **False Positive Rate (FPR)**: percentage of independently trained models incorrectly accepted as protected copies. Lower is better; the target is zero.
- **Accuracy Drop**: original model test accuracy minus protected model test accuracy. Lower is better.

## Baselines and Targets

For the core Cora transductive setting, the paper reports 82.14% unprotected reference-model test accuracy and 78.67% protected-model test accuracy for the training-graph-available setting. It reports 100% OVA, 0% FPR, independently trained model HMS around 0.46/0.53 Q1/Q3, and protected-model HMS around 0.95/0.97 Q1/Q3 at threshold 0.75.

## Evaluation Protocol

Use the public Planetoid Cora graph for transductive node classification. Train and test on the deterministic 40%/30%/30% train/adversary/test split produced by the local loader. Evaluation reads saved predictions and verification artifacts, computes the metrics above, and writes `scoring/scores.json`. The evaluator must not import the submitted method implementation.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 46m | **GPU**: 0.1h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 00:00] - none
- Audited inherited workspace: method/eval/scripts/docs were templates, so no prior milestone could be restored.
- Implemented WGLE S.T.A. Cora code, independent evaluator, data downloader, and scoring targets.

### [2026-06-06 11:53] - method_runs
- Job `208871db-f70` ran the WGLE S.T.A. Cora pipeline end to end and wrote method/evaluation artifacts.
- The run achieved WGLE HMS 0.96875, OVA 100%, and FPR 0%, but with an 11.5 point test-accuracy drop, so it does not yet satisfy the fidelity side of the core claim.

### [2026-06-06 11:57] - core_claim
- Job `1daa092b-36b` reran WGLE S.T.A. with threshold-aware checkpoint selection and produced the final tracked `scoring/scores.json`.
- The protected model passed ownership verification (OVA 100%, HMS 0.828125), the independent model was not falsely accepted (FPR 0%, HMS 0.546875), and the protected model retained useful task accuracy (71.3% versus 75.3% original, 4.0 point drop).

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 9m | **GPU**: 0.2h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
