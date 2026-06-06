# Scientist Constraints

## Data

Use only the provided Planetoid Cora graph files and the masks produced by `data/planetoid.py` for this benchmark. External graph datasets, extra labels, or alternative test splits are not allowed because they change the ownership-verification population.

## Model Family

Use a GNN for node classification on the provided graph. Do not replace the task with an MLP on node features alone or with a non-graph classifier, because the benchmark is specifically about ownership verification for graph neural networks.

## Evaluation Interface

Submit predictions and verification artifacts in the same format consumed by `eval/evaluate_wgle.py`. Do not edit the evaluator to add method-specific logic.

## Compliance Checklist

- [ ] Uses only the local Planetoid Cora graph and split
- [ ] Uses a node-level GNN, not a non-graph classifier
- [ ] Evaluates through `scripts/evaluate.sh` without importing from `method/`
