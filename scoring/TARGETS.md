# Evaluation Targets

## Primary: cora_transductive_sta_effectiveness_fidelity

Tests whether a protected GNN can be identified from black-box outputs in the core Cora transductive ownership-verification setting.
- **Metric**: `ownership_verification_accuracy` (higher is better)

## Constraint: cora_transductive_sta_effectiveness_fidelity

Tests whether independently trained models avoid false ownership claims and the protected model preserves normal node-classification utility.
- **Metrics**: `false_positive_rate` (lower is better), `test_accuracy` (higher is better), `accuracy_drop` (lower is better)

## Identifier Quality: cora_transductive_sta_effectiveness_fidelity

Tests whether the recovered identifier from the protected model is clearly above the verification threshold.
- **Metric**: `hamming_similarity` (higher is better for the protected model)

## Robustness: cora_transductive_sta_finetuning_robustness

Tests whether ownership verification remains effective, without false positives, after both owner and non-owner models are fine-tuned on the adversary graph.
- **Metrics**: `ownership_verification_accuracy` (higher is better), `false_positive_rate` (lower is better), `hamming_similarity` (higher is better)

## Robustness: cora_transductive_sta_pruning_robustness

Tests whether ownership verification remains measurable after strong L1 pruning and whether the pruning attack creates ownership collisions.
- **Metrics**: `ownership_verification_accuracy` (higher is better), `false_positive_rate` (lower is better), `hamming_similarity` (higher is better)
