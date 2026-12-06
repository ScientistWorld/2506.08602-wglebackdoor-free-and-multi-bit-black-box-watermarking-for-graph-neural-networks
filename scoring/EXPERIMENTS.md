# Experiment Overview

All three experiments score the same submission (one shared 64-edge key + 50 protected models of
the fixed GAT, one per registered identifier) on transductive Cora. The evaluator rebuilds every
model from its weights; independently trained models, labels, the original model's predictions
and the attacks are owned by the evaluator.

## cora_transductive_ownership_fidelity (weight 0.5)

Establishes the headline claim: an owner can read a distinct multi-bit identifier out of each of
many protected models through a single black-box query graph, without accusing independently
trained models and without changing the model's task behaviour. Scored by how closely the
recovered bits match each model's own identifier, how many models are verified (similarity >=
0.75 and correctly identified among all 50 identifiers), and how often a protected model's
prediction on held-out nodes differs from the unprotected original's. Any accepted independent
model, or a held-out accuracy drop above 6 points, fails the run.

Reference (hidden test): HMS 0.9575, OVA 100%, prediction change 5.92% (accuracy 82.21% vs 82.90%).
No-watermark baseline: HMS 0.505, OVA 0%, change 0%.

## cora_transductive_finetuning_robustness (weight 0.35)

Establishes whether the identifier survives an adversary who fine-tunes a stolen copy on their
own labelled graph (the paper reports this as a weak point on Cora). Scored by identifier
similarity and verification rate after the evaluator's fine-tuning attack, on a fixed subset of
the protected models; fine-tuned independent models must still not be accepted.

Reference: HMS 0.842, OVA 100%. No-watermark baseline: HMS 0.501, OVA 0%.

## cora_transductive_pruning_robustness (weight 0.15)

Establishes whether the identifier survives magnitude pruning of a stolen copy (70% of the
nonzero entries of every linear weight). Scored by identifier similarity and verification rate
after the evaluator's pruning; pruned independent models must still not be accepted.

Reference: HMS 0.767, OVA 72%. No-watermark baseline: HMS 0.500, OVA 0%.
