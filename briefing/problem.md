# Problem Definition

## Research Question

How can the owner of a node-classification GNN embed a multi-bit owner identifier into the model
so that it can later be read back through black-box API access alone (posterior probabilities
for the nodes of one fixed query graph), while the model keeps its normal task behaviour, no
independently trained model is ever mistaken for a copy, and the identifier survives the
post-processing an adversary applies to a stolen copy?

## Setting of this benchmark

- **Graph and task.** Public Planetoid Cora (2,708 nodes, 10,556 directed edges, 1,433 binary
  bag-of-words features, 7 classes), transductive node classification. Nodes are split 40/30/30
  into the owner's training graph, the adversary's graph and held-out test nodes. The owner sees
  the whole graph structure and all features, but labels only for its training nodes.
- **Model.** A fixed 4-layer GAT (`data/gat.py`). The owner starts from a fixed, already trained,
  unprotected original model (`data/original_gat.pt`).
- **Identifiers.** Fifty registered 64-bit identifiers (`data/watermarks.json`). The owner must
  deliver fifty protected models, model *i* carrying identifier *i*, and all fifty must be read
  through **one shared key**: 64 edges of the training graph. The verifier queries a suspect
  model once on the full graph, turns each key edge into one bit, and compares the bit string
  with the registered identifiers.
- **Adversary.** A stolen copy may be fine-tuned on the adversary graph's labels or
  magnitude-pruned before it is deployed.

## Why It Matters

GNNs are deployed behind APIs where theft or unauthorized resale is plausible and white-box
inspection is not available. Trigger-based (backdoor) watermarks create an exploitable attack
surface, and zero-bit schemes need a separate trigger set per protected model. A multi-bit,
trigger-free identifier that one query graph can read for many owners avoids both, provided it
neither costs task fidelity nor accuses independently trained models.

## Success Criteria

High identifier recovery and ownership verification on all fifty protected models; predictions
on held-out nodes that stay close to the original model's; zero false acceptances of
independently trained models (also after they are fine-tuned or pruned); and identifiers that
remain verifiable after the adversary's fine-tuning and pruning.
