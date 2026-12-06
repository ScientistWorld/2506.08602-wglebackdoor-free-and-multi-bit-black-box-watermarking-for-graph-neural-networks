# Overview

- **Paper ID:** 2506.08602
- **Title:** WGLE: Backdoor-free and Multi-bit Black-box Watermarking for Graph Neural Networks
- **Domain:** Graph Neural Networks / Model Ownership Verification
- **TL;DR:** Embed a multi-bit owner identifier into a node-classification GNN so that it can be
  read from black-box posteriors on one fixed query graph, without backdoor triggers.

## Short Summary

The paper addresses ownership verification for node-level GNNs under black-box access. Existing
watermarks rely on backdoor behaviour and are zero-bit; fingerprinting is costly and collides
after post-processing. The paper reads a multi-bit identifier from relations between the
predictions of connected nodes on a fixed set of edges, and reports perfect ownership
verification with zero false positives while keeping task accuracy close to the original model,
with weaker robustness on small graphs such as Cora.

## Benchmark

Transductive Planetoid Cora with the paper's 4-layer GAT. A submission delivers one shared
64-edge key and 50 protected models (one per registered identifier) derived from a fixed
original model. The hidden test rebuilds the models from their weights and scores identifier
recovery, ownership verification and fidelity, plus robustness to the adversary's fine-tuning and
magnitude pruning, with false positives against hidden independently trained models as a hard
constraint. See `briefing/evaluation.md`.

## Reference result (hidden test)

The paper's method with the paper's settings: HMS 0.9575, OVA 100%, prediction change 5.9% (test
accuracy 82.21% vs 82.90% for the original), no false positives; after fine-tuning HMS 0.842 /
OVA 100%; after 70% pruning HMS 0.767 / OVA 72%.
