# WGLE:Backdoor-free and Multi-bit Black-box Watermarking for Graph Neural Networks

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.08602"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.08602-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.08602](https://arxiv.org/abs/2506.08602) |
|:---|:---|
| **Domain** | Graph Neural Networks / Model Ownership Verification |
| **TL;DR** | WGLE embeds multi-bit ownership identifiers into GNN prediction relationships on graph edges, enabling black-box verification without backdoor triggers. |

## Summary

The paper addresses ownership verification for node-level GNNs under black-box access. Existing watermarking methods typically rely on backdoor behavior, while fingerprinting methods can be costly and collision-prone. WGLE uses edge-level relational leakage, measured by LDDE, as the carrier for a multi-bit watermark. The paper reports perfect ownership verification with zero false positives across its main benchmarks while keeping task accuracy close to the original model.

## Problem

How can ownership of a node-classification GNN be verified through black-box API access while preserving the model's normal task behavior, avoiding exploitable trigger/backdoor behavior, and allowing many distinct owner identifiers to be checked with the same public graph query?

## The paper's method

WGLE is a black-box GNN watermarking method that encodes a multi-bit identifier in relationships between connected node predictions rather than in a backdoor misclassification behavior.

## Key results of the paper

- Main effectiveness target: 100% OVA and 0% FPR across reported datasets/settings.
- Core fidelity target on Cora transductive S.T.A.: protected-model TAC 78.67% versus original TAC 82.14%.
- Multi-bit verification uses HMS threshold 0.75 for a 64-bit identifier.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +185.8 |
| `gpt-5.5-xhigh` | +118.1 |
| `gpt-5.6-luna-xhigh` | +39.4 |
| `gpt-5.6-terra-xhigh` | -45.0 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.08602 --mode innovate --agent claude-code
sw evaluate 2506.08602
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

