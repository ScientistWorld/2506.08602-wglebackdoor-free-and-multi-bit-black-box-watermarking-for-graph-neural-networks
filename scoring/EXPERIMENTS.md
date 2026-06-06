# Experiment Overview

## cora_transductive_sta_effectiveness_fidelity

Tests the headline ownership-verification claim on a single public node-classification graph in the transductive setting. The experiment checks that the protected model is accepted as owned, an independently trained model is not falsely accepted, and the protected model remains useful on the standard test nodes.

Final reproduced result (`6bfb1daa-b61`): WGLE S.T.A. achieved 100% ownership verification accuracy with HMS 0.828125, while the independent model stayed below threshold with HMS 0.578125 and FPR 0%. The watermarked model retained 81.06% test accuracy versus 82.41% for the original GAT.
