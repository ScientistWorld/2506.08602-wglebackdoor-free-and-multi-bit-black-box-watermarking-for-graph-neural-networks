# Research Direction

## Research Problem

Black-box, multi-bit ownership verification for node-level GNNs: many protected copies of one
original model, each readable through the same fixed query graph and key, with no false
accusations of independently trained models and minimal change to task behaviour.

## Where improvement is possible

- Identifier recovery is not perfect (reference HMS 0.9575 on clean models).
- Robustness: after adversary fine-tuning the reference keeps HMS 0.842, after 70% magnitude
  pruning HMS 0.767 with only 72% of models verified.
- Fidelity: the reference changes the predicted class of 5.9% of held-out nodes.
Better key selection, embedding objectives, robustness-aware training and fidelity-preserving
training are all in scope.

## Core Contribution Scope

Trigger-free black-box ownership verification for GNNs read from the model's posteriors on the
fixed Cora graph, under the fixed architecture, identifiers, key size, threshold and attacks.

## Out of Bounds

- White-box verification (inspecting weights) as the verification channel.
- Backdoor triggers (modified features or injected nodes/edges) as the protected signal.
- Using labels of non-training nodes, external data, or modifying the evaluator, the identifiers,
  the threshold or the attacks.
