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
