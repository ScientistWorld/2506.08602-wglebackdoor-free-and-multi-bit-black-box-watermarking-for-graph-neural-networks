# Experiment Overview

## cora_transductive_ownership_fidelity

Tests the headline ownership-verification claim on a single public node-classification graph in the transductive setting. The experiment checks that the protected model is accepted as owned, an independently trained model is not falsely accepted, and the protected model remains useful on the standard test nodes.

Current baseline result: the protected model reaches 100% ownership verification accuracy with HMS 0.828125, while the independent reference model stays below threshold with HMS 0.578125 and FPR 0%. The protected model retains 81.06% test accuracy versus 82.41% for the unprotected reference model.

## cora_transductive_finetuning_robustness

Tests whether a protected model remains identifiable after the suspect model is further trained on the adversary split. The experiment should preserve a clear gap between the protected and independent models while keeping false positives at zero.

## cora_transductive_pruning_robustness

Tests whether a protected model remains identifiable after a high-ratio unstructured pruning attack. The experiment checks whether the identifier survives model compression and whether an equally pruned independent model remains below the ownership threshold.
