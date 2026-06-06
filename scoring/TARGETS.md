# Evaluation Targets

## Primary: cora_transductive_ownership_fidelity

Tests whether a protected GNN can be identified from black-box outputs in the core Cora transductive ownership-verification setting.
- **Metrics**: `ownership_verification_accuracy` and `hamming_similarity` (higher is better). OVA is the headline pass/fail claim; HMS is the continuous ranking signal.

## Constraint: cora_transductive_ownership_fidelity

Tests whether independently trained models avoid false ownership claims and the protected model preserves normal node-classification utility.
- **Metrics**: `false_positive_rate` (lower is better), `test_accuracy` (higher is better), `accuracy_drop` (lower is better)

## Identifier Quality: cora_transductive_ownership_fidelity

Tests whether the recovered identifier from the protected model is clearly above the verification threshold.
- **Metrics**: `hamming_similarity`, `ownership_hamming_gap` (higher is better for the protected model)

## Robustness: cora_transductive_finetuning_robustness

Tests whether the protected model remains identifiable after adversary-side fine-tuning while independently trained models still avoid false ownership claims.
- **Metrics**: `ownership_verification_accuracy`, `hamming_similarity`, `ownership_hamming_gap` (higher is better), `false_positive_rate` and `accuracy_drop` (lower is better)

## Robustness: cora_transductive_pruning_robustness

Tests whether the protected model remains identifiable after unstructured L1 pruning while independently trained models still avoid false ownership claims.
- **Metrics**: `ownership_verification_accuracy`, `hamming_similarity`, `ownership_hamming_gap` (higher is better), `false_positive_rate` and `accuracy_drop` (lower is better)
