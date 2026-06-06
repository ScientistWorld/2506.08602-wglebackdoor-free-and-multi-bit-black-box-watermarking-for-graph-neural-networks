# Overview

- **Paper ID:** 2506.08602
- **Title:** WGLE: Backdoor-free and Multi-bit Black-box Watermarking for Graph Neural Networks
- **Domain:** Graph Neural Networks / Model Ownership Verification
- **TL;DR:** WGLE embeds multi-bit ownership identifiers into GNN prediction relationships on graph edges, enabling black-box verification without backdoor triggers.

## Short Summary

The paper addresses ownership verification for node-level GNNs under black-box access. Existing watermarking methods typically rely on backdoor behavior, while fingerprinting methods can be costly and collision-prone. WGLE uses edge-level relational leakage, measured by LDDE, as the carrier for a multi-bit watermark. The paper reports perfect ownership verification with zero false positives across its main benchmarks while keeping task accuracy close to the original model.

## Key Results

- Main effectiveness target: 100% OVA and 0% FPR across reported datasets/settings.
- Core fidelity target on Cora transductive S.T.A.: protected-model TAC 78.67% versus original TAC 82.14%.
- Multi-bit verification uses HMS threshold 0.75 for a 64-bit identifier.

## Reproduction Status

- Reproduced the Cora/GAT S.T.A. core claim at reduced training scale.
- Final reproduced WGLE result: OVA 100%, FPR 0%, HMS 0.828125, TAC 81.06%.
- Final reproduced original GAT TAC: 82.41%, so the WGLE accuracy drop is 1.35 points.
