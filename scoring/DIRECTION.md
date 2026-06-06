# Research Direction

## Research Problem

The benchmark concerns black-box ownership verification for node-level GNNs. The goal is to identify copied protected models while preserving primary node-classification behavior and avoiding false claims against independently trained models.

## Core Contribution Scope

Work must stay within backdoor-free or low-risk black-box ownership verification for GNNs using graph/query behavior. Improvements should address identifier reliability, false-positive control, task fidelity, or multi-bit capacity in this problem setting.

## Out of Bounds

- Switching to white-box parameter inspection as the main verification channel.
- Using backdoor trigger misclassification as the protected signal.
- Changing the benchmark into a different graph task, such as graph-level classification.
- Improving scores by adding external data or changing the test split rather than improving the verification method.
