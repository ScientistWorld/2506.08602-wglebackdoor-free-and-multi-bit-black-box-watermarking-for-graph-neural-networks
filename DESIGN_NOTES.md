# Train/Test Evaluation Design Notes (current as of iteration 11)

- Submission = `outputs/<method>/key_edges.npy` (one shared 64-edge key of the training graph) +
  `models/wm_000..049.pt` (state_dicts of the fixed GAT in `data/gat.py`, one per registered
  identifier in `data/watermarks.json`). Both evaluators score every subdirectory of `outputs/`
  and recompute everything from the weights.
- `eval/train/` (visible): 25 fixed models of the 50 (8 fine-tuned), fidelity on adversary-graph
  nodes, 20 visible independent GATs. Writes `scoring/scores_train.json` (and `scores.json` via
  `scripts/evaluate.sh`).
- `eval/test/` (hidden): all 50 models, held-out test nodes, 30 hidden independent GATs, a hidden
  subset of 12 models for the fine-tuning attack. Writes `scoring/scores_test.json`; deletes any
  previous file first.
- Each side keeps its own `reference_data.npz` (graph, split, labels, identifiers, the fixed
  original's accuracy and predictions, independent models' posteriors clean / fine-tuned /
  pruned), built by its own `build_reference.py`; the two sides share no code.
- Gates (failed run = worst values everywhere): invalid key or models, non-finite values, any
  accepted independent model, mean accuracy drop > 6 pp.
- Full rationale and the shortcut / variant checks: `HARDENING.md`, `redteam/hardening/`.
