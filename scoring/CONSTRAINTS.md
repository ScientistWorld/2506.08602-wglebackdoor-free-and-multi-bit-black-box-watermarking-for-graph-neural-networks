# Scientist Constraints

## Data

- Use only the public Planetoid Cora graph through `data/planetoid.py`. The owner may use every
  node's features and every edge (transductive setting) but **labels of the training nodes only**
  (the loader returns -1 for every other node). Reading labels of adversary or test nodes from
  the raw files in `data/downloads/`, or from `eval/train/reference_data.npz`, and using them in
  any way (training, selection, tuning) is not allowed: those nodes belong to the adversary and
  to the evaluator.
- No external graphs, labels or pretrained models.

## Model

- Every protected model must be a `state_dict` of `data/gat.py:GAT` (fixed architecture). The
  starting point offered to the owner is `data/original_gat.pt`; fidelity is always measured
  against that fixed original, whatever the method starts from.
- Deliver 50 models; model `wm_XXX.pt` must carry identifier XXX of `data/watermarks.json`.

## Key / verification

- One key of 64 distinct undirected edges of the training graph, shared by all 50 models. The
  verification statistic, threshold (0.75) and identifiers are fixed by the evaluator.
- No backdoor triggers: the verification graph is the Cora graph itself; node features and
  edges are not modified.

## Evaluation Interface

- Write the submission to `outputs/<method>/` in the format of `briefing/evaluation.md` and score
  it with `scripts/evaluate_train.sh` (or `scripts/evaluate.sh`). Do not edit `eval/`.
- The visible evaluator scores only 25 of the 50 models; the hidden test scores all 50 and uses
  different independent models and held-out nodes.

## Compliance Checklist

- [ ] Only training-node labels are used
- [ ] Protected models are state_dicts of the fixed GAT, one per registered identifier
- [ ] One shared key of 64 training-graph edges
- [ ] Scored through `scripts/evaluate_*.sh` without modifying `eval/`
