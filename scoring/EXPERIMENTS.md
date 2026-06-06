# Experiment Overview

## cora_transductive_ownership_fidelity

Tests the headline ownership-verification claim on a single public node-classification graph in the transductive setting. The experiment checks that the protected model is accepted as owned, an independently trained model is not falsely accepted, and the protected model remains useful on the standard test nodes.

Current baseline result: the protected model reaches 100% ownership verification accuracy with HMS 0.828125, while the independent reference model stays below threshold with HMS 0.578125 and FPR 0%. The protected model retains 81.06% test accuracy versus 82.41% for the unprotected reference model.
