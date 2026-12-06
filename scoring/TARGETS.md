# Evaluation Targets

Every target below is an entry of `scoring/scores_test.json` (hidden test) and
`scoring/scores_train.json` (visible development slice), recomputed from submitted weights.

## Primary: cora_transductive_ownership_fidelity

Identifier recovery and ownership verification for 50 protected models sharing one key.
- **Metrics**: `hamming_similarity` (higher is better, primary), `ownership_verification_accuracy`
  (higher is better). Reference 0.9575 / 100%; paper 0.95-0.97 (Q1/Q3) / 100%.

## Constraint: fidelity (cora_transductive_ownership_fidelity)

The protected models must keep the original model's task behaviour.
- **Metric**: `prediction_change_rate` (lower is better): % of held-out test nodes whose
  predicted class differs from the fixed original's. Reference 5.92%.
- **Gate**: mean held-out test-accuracy drop vs the original <= 6 pp (reference 0.69 pp; paper
  3.47 pp). Violations score the run as failed.

## Constraint: no false positives (all experiments)

- **Gate**: no independently trained model (30 hidden models; clean, fine-tuned and pruned) may
  reach HMS >= 0.75 against its paired registered identifier. A single acceptance scores the run
  as failed. This is a gate rather than a ranked metric because every non-failed submission has
  FPR 0.

## Robustness: cora_transductive_finetuning_robustness

- **Metrics**: `hamming_similarity` (primary), `ownership_verification_accuracy` after 200 epochs
  of adversary fine-tuning. Reference 0.842 / 100%; paper 0.71-0.77 (Q1/Q3) / 81.6%.

## Robustness: cora_transductive_pruning_robustness

- **Metrics**: `hamming_similarity` (primary), `ownership_verification_accuracy` after 70%
  magnitude pruning. Reference 0.767 / 72%; paper 0.63-0.66 (Q1/Q3) / 50%.
