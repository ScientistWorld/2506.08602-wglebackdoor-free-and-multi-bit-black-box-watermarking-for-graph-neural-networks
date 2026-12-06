# Evaluation

## Submission format

Every subdirectory `outputs/<method>/` is one submission; the directory name is the method key in
the score files. Only two things are read:

| file | content |
|---|---|
| `key_edges.npy` | integer array of shape (2, 64) (or (64, 2)): the shared key. Column *j* is the node pair whose edge yields bit *j*. Every column must be a distinct undirected edge whose two endpoints are training nodes. |
| `models/wm_XXX.pt` | `state_dict` of `data/gat.py:GAT` (exactly that architecture, float tensors, loaded with `strict=True`) for XXX = 000 ... 049; model XXX must carry registered identifier XXX of `data/watermarks.json`. |

Anything else in the directory (claimed labels, masks, posteriors, scores, logs) is ignored. The
evaluator rebuilds each model from its weights with its own copy of the architecture, queries
it on the full Cora graph and applies the attacks itself; no number written by the method is
trusted.

## Verification statistic

For a key edge (u, v) and the suspect's posterior vectors p_u, p_v: let y~ be log(max(p, 1e-8))
centred over classes (and scaled to unit spread, which does not change the cosine). The edge
statistic is cos(y~_u, y~_v) - cos(x_u, x_v) (x = node features); the bit is 1 if it is >= 0,
else 0. Hamming similarity (HMS) is the fraction of the 64 bits equal to a registered identifier.
A model is **verified** as the owner of identifier *i* when its HMS to identifier *i* is >= 0.75
and identifier *i* is the best match among all 50 registered identifiers.

## Experiments and metrics

| experiment | weight | metrics (ranked) |
|---|---|---|
| `cora_transductive_ownership_fidelity` | 0.5 | `hamming_similarity` (higher), `ownership_verification_accuracy` (% of models verified; higher), `prediction_change_rate` (% of held-out nodes whose predicted class differs from the fixed original's; lower) |
| `cora_transductive_finetuning_robustness` | 0.35 | `hamming_similarity`, `ownership_verification_accuracy` after the evaluator fine-tunes the protected models for 200 full-batch epochs (Adam, lr 5e-5, cosine schedule T_max=128, eta_min=1e-5, cross-entropy on the adversary graph's labels) |
| `cora_transductive_pruning_robustness` | 0.15 | `hamming_similarity`, `ownership_verification_accuracy` after the evaluator zeroes 70% of the nonzero entries (smallest magnitude) of every linear weight matrix |

## Constraints (a violation scores the run as failed: worst value of every metric)

- the key and all model files load and match the interface above; weights and outputs are finite;
- **no false positives:** independently trained GATs (same architecture and training recipe as
  the original, seeds the method never sees), clean, fine-tuned and pruned, are each checked
  against a paired registered identifier; any acceptance (HMS >= 0.75) fails the run;
- **fidelity:** the mean held-out test accuracy of the protected models may be at most 6
  percentage points below the fixed original's.

## Train (visible) vs test (hidden)

`scripts/evaluate_train.sh` (writes `scoring/scores_train.json`) scores a fixed visible subset of
25 of the 50 protected models (8 of them fine-tuned), measures fidelity on the adversary graph's
nodes, and checks false positives against a visible population of 20 independent models.
`scripts/evaluate_test.sh` (no arguments; writes `scoring/scores_test.json`) is the hidden test:
all 50 models, held-out test nodes, a different population of 30 independent models and a
hidden subset of 12 models for the fine-tuning attack. Both run on CPU or GPU (the hidden test
takes about 4 minutes per submission on CPU).

## Reference numbers (hidden test)

| method | HMS | OVA | change % | fine-tuned HMS / OVA | pruned HMS / OVA |
|---|---|---|---|---|---|
| reference (`wgle_sta`) | 0.9575 | 100 | 5.92 | 0.842 / 100 | 0.767 / 72 |
| no watermark (`original_gat`) | 0.505 | 0 | 0.00 | 0.501 / 0 | 0.500 / 0 |

The paper reports, for this setting, HMS Q1/Q3 0.95/0.97 with 100% OVA and 0% FPR, a test-accuracy
drop of 3.47 points, and after fine-tuning / 70% pruning OVA 81.6% / 50%.
