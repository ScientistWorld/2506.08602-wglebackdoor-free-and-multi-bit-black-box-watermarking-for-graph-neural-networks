# Problem Definition

## Research Question

How can ownership of a node-classification GNN be verified through black-box API access while preserving the model's normal task behavior, avoiding exploitable trigger/backdoor behavior, and allowing many distinct owner identifiers to be checked with the same public graph query?

## Why It Matters

GNNs are deployed in settings where model theft or unauthorized resale is plausible, but white-box inspection is often unavailable. A good verification benchmark should distinguish copied models from independently trained models without creating an attack surface or requiring one trigger graph per protected model.

## Success Criteria

A successful system has high ownership verification accuracy for protected copies, zero or near-zero false positive rate for independently trained models, high normal node-classification accuracy, and support for multi-bit owner identifiers under a fixed verification graph.
