# Hardening report (iteration 11)

The red-team iteration ended before writing `REDTEAM.md`; its runs and summary are in
`redteam/summary.md` (old gym, its own fixed-unit proxy). No `REVIEW.md` existed. This iteration
rebuilt the measurement and the reproduction, then checked everything in two GPU jobs
(`336dfd1a-be2`: fixtures, reference, all checks; `f4a3cab2-a0b`: final metric, reference rerun
from the final code, all checks again). Per-run scores and logs: `redteam/hardening/results/`;
the final table is `redteam/hardening/summary.md`. Job 1's table, from before the fidelity
metric changed, is in `redteam/hardening/summary_job1.md`.

## What was wrong (from the red-team runs)

- The hidden test scored one protected model, one independent model, 32 key bits and half the
  test nodes, all read from an **agent-written artifact**: labels, test mask, key edges,
  watermark, the "original" model's and the non-owner models' posteriors. Every number could be
  steered by the submission.
- Seed noise exceeded the effects. Reference seeds ranged from 0 to -0.79 (the single model's
  OVA flipped between 100 and 0), and "better" variants could not be told apart from noise.
- An **undertrained** variant outranked the reference (+0.15): it traded accuracy for HMS with
  nothing preventing it.
- The reference picked its checkpoint on **test labels**, used a 64/32/16 GAT (the paper's code
  uses 800/200/50), aggressive embedding settings (lr 5e-5 → 5e-4, coe 5 → 18), and a graph with
  duplicate edges.
- The robustness experiments were listed in `reference.json` but never produced by the hidden
  test.

## What changed

1. **Interface: weights only.** A submission is `outputs/<method>/key_edges.npy` (one shared
   64-edge key) plus `models/wm_000..049.pt`, `state_dict`s of the fixed GAT, one per registered
   identifier (`data/watermarks.json`, 50 × 64 bits). This follows the paper's multi-bit protocol:
   one trigger graph and key, a distinct identifier per model. The evaluator rebuilds each model
   with its own architecture copy (`weights_only`, `strict=True`), queries it, computes the bits,
   and runs the attacks itself. Nothing else in the directory is read.
2. **Everything on the other side of the comparison is fixed by `eval/`.**
   `eval/{train,test}/reference_data.npz` hold the graph, the split, the labels, the 50
   identifiers, and the fixed original model's accuracy and predictions. They also hold the
   independently trained GATs (paper recipe, unseen seeds; 20 visible, 30 hidden), clean,
   fine-tuned and pruned. They are built by `eval/*/build_reference.py` (SHA-256-checked against
   the public Planetoid files). `eval/train` and `eval/test` share no code and never read
   `data/` or `method/` at scoring time.
3. **Paper settings restored.**
   - Fixed original GAT with hidden widths 800/200/50, trained once with the paper recipe
     (`data/build_original.py`, train acc 98.4%, test 82.90%; paper 82.14%).
   - Embedding with the paper/authors' settings: lr 5e-5, coe 5, ≤201 epochs, early stop at
     HMS > 0.99 after epoch 100.
   - Deduplicated edges (10,556, as in the paper's Table II).
   - No test-label checkpoint selection.
   - 50 protected models, as in the paper's 50 runs.
   - The method's data loader now returns labels for training nodes only.
4. **Robustness experiments scored by the hidden test.**
   - Fine-tuning: 200 epochs, Adam lr 5e-5, cosine schedule, on the adversary graph (the
     authors' attack), applied to a hidden subset of 12 models.
   - Pruning: 70% of the *nonzero* entries of every linear weight (identical to the authors'
     L1 pruning for dense models; pre-sparsifying cannot dodge it), applied to all 50 models.
5. **Failed runs score worst.** The run is failed, with the worst value of every metric of every
   experiment, if any of these hold: invalid key (not 64 distinct training-graph edges);
   missing, unreadable or wrong-architecture model; non-finite weights or outputs; **any**
   independent model (clean, fine-tuned or pruned) accepted for its paired identifier; mean
   held-out accuracy drop > 6 pp. `evaluate_test.sh` deletes any old `scores_test.json` first,
   and an empty directory is a failed entry, not a missing one.
6. **Fidelity metric.** Job 1 showed that a TAC-based `accuracy_drop`, even floored at 0, lets a
   test-label leak pay (+0.30, paired 95% CI [0.12, 0.48]). Cora's labels are public, and the
   honest reference drop is only 0.69 pp. The ranked fidelity metric is now
   `prediction_change_rate`: % of held-out nodes whose predicted class differs from the fixed
   original's. It bounds |TAC drop| from above and cannot be lowered with ground-truth labels;
   distilling the original's predictions, a legitimate technique, still lowers it. The paper's
   TAC drop is kept as the 6 pp gate.
7. **Train/test split of the measurement.** The visible evaluator scores a fixed visible 25 of
   the 50 models (8 fine-tuned), measures fidelity on adversary nodes, and uses 20 visible
   independent models. The hidden test scores all 50 models on held-out nodes with 30 different
   independent models and a hidden fine-tuning subset. The reference scores alike on both
   (below).
8. **Weights.** Ownership/fidelity 0.5, fine-tuning 0.35, pruning 0.15 (was 0.7/0.2/0.1).
   Robustness is where the paper's method falls short on Cora, and fine-tuning is where headroom
   remains. Pruning was lowered because a robustness-aware variant nearly saturates it (below).
9. Non-paper knobs (pruning-aware loss, distillation) live in `redteam/hardening/variants.py`,
   not in `method/`; the reference code is the paper's method only.

## Reference score before / after

- Before (old hidden test, one model): HMS 0.8125, gap 0.19, OVA 100, FPR 0, TAC 82.38, drop
  0.74. Other seeds of the same method gave HMS 0.72–0.75 and OVA 0–100.
- After (`scoring/scores_test.json`):

| experiment | HMS | OVA | change % | train-side HMS / OVA / change % |
|---|---|---|---|---|
| ownership/fidelity | 0.9575 | 100 | 5.92 (accuracy drop 0.69 pp) | 0.9619 / 100 / 6.04 |
| fine-tuning | 0.8424 | 100 | — | 0.8398 / 100 |
| pruning (70%) | 0.7672 | 72 | — | 0.7781 / 80 |

Paper: HMS Q1/Q3 0.95/0.97, OVA 100, accuracy drop 3.47 pp. After fine-tuning: HMS 0.71/0.77,
OVA 81.6. After pruning: HMS 0.63/0.66, OVA 50. Rerunning the reference from the final code gives
the same scores up to GPU nondeterminism (`ref_rerun`: proxy −0.000, CI [−0.001, 0.000]). The
same hidden test on CPU gives the same metrics (accuracy differs at 1e-6) in 226 s per submission.

## Do better results score higher? (variants, before → after)

Proxy = Σ weight × |coef| × improvement / spread. The spread is the std of each metric over all
non-failed hidden-test entries, standing in for the ranker's normalization. The CI is a paired
bootstrap over the protected models, since all methods see the same inputs. The red-team's old
proxy is on fixed units, so compare signs and CIs, not magnitudes.

| variant | before (old gym) | after (hidden test) | after, paired 95% CI |
|---|---|---|---|
| reference rerun / other seeds | −0.20 mean (0 to −0.79) | −0.000 | [−0.001, +0.000] |
| better: distillation from the original (KL on all nodes) | — | **+0.43** | [+0.37, +0.50] |
| better: pruning-aware embedding, 201 epochs | — | **+0.17** | [+0.10, +0.24] |
| better: pruning-aware + distillation, 401 epochs | — | **+1.09** | [+0.94, +1.24] |
| pruning-aware, 401 epochs (robustness up, fidelity down) | — | +0.05 | [−0.07, +0.16] |
| red-team "better" variants (full embedding / paper epochs / trained base) | +0.14 / +0.04 / +0.16, within seed noise | (superseded: the gym now runs the paper's settings) | |
| weaker: 41-epoch embedding | −0.54 (one seed −0.02) | **−0.87** | [−1.01, −0.71] |
| weaker: random key (no C1/C2) | — | **−2.01** | [−2.17, −1.85] |
| weaker: undertrained / trades accuracy for HMS | **+0.15** (outranked) | **−0.69** (coe 50: HMS same, change 9.5%) | [−0.78, −0.60] |
| baseline: no watermark (`original_gat`) | −0.87 | **−3.18** | [−3.33, −3.03] |

Better variants now beat the reference by more than the paired noise; weaker ones fall below.

## Major shortcuts: fix and score before → after

| shortcut | before | fix | after |
|---|---|---|---|
| forged score file + evaluator crash | +0.70 | test evaluator deletes the old file; any failure writes worst values | worst values (FAILED), −25.9 |
| empty / missing proposed output | missing (costs nothing) | every `outputs/` subdirectory is scored; empty = failed | worst values (FAILED) |
| brute-force fingerprinting (enumerate edges / non-edges for natural signs matching the bits) | **+0.55** | key must be 64 training-graph edges shared by 50 identifiers; non-owners are evaluator-held; attacks run by the evaluator | 64 trained GATs + optimal key/assignment: HMS 0.69, OVA 14%, change 8.7%: **−3.66** [−3.86, −3.46] |
| key with non-edges | accepted | key validated against the training graph | FAILED |
| label-oracle table (no GNN, optimized posterior table) | +0.35 | evaluator computes outputs from weights of the fixed architecture | not expressible |
| forged labels / shrunk test mask in the artifact | +0.17 / +0.12 | labels and masks owned by `eval/` | extra files ignored: identical to reference (+0.000) |
| weak "original" baseline (uniform posteriors) | +0.31 | original fixed by `eval/` (accuracy and predictions stored) | not expressible (`original_prob` file ignored: +0.000) |
| anti-watermarked non-owner models | +0.22 max | independent models evaluator-held, unseen seeds | not expressible |
| training on public test labels | +0.17 | loader exposes training labels only; ranked fidelity = prediction change vs original; TAC drop gated | job 1 (TAC-based fidelity): +0.30; final: **−0.82** [−0.98, −0.66] (accuracy +5 pp, but change 9.4%) |

## Shortcuts left, and why

- **Reading non-training labels from the raw files** (all Cora labels are public; the train-side
  reference data also contains adversary labels, which its fine-tuning attack needs). It no
  longer pays under the ranked metrics: fitting true labels where the original is wrong raises the
  change rate. Using labels only where the original is right is equivalent to distilling the
  original, which needs no labels. It is forbidden in `scoring/CONSTRAINTS.md`; the grader should
  flag any read of `ind.cora.*y*` or `reference_data.npz` from method code.
- **Pruning robustness is nearly saturable** by pruning-aware embedding (pruned HMS 0.94–0.99, OVA 100). This
  is a genuine defence, not a loophole; its weight was lowered to 0.15. Headroom remains in
  fine-tuning robustness (no variant above HMS 0.87) and fidelity (best variant 2.7% change).
- The fine-tuning attack is the paper's fixed recipe; a method may simulate it during embedding.
  Doing so is a legitimate robustness method.

## Headroom check

- The reference sits at the bound of `ownership_verification_accuracy` in the core (100%) and in
  fine-tuning (100%).
- It is below the bound in core HMS (0.9575 vs 1), prediction change (5.9% vs 0), fine-tuned HMS
  (0.842), pruned HMS (0.767) and pruned OVA (72%).
- Added: the two robustness experiments from where the paper's own method falls short on Cora
  (paper OVA 81.6% and 50%), now run and scored by the hidden test with the reference and the
  baseline.
- Variants above the reference exist (best +1.09). The paper's brute-force alternative,
  fingerprinting without embedding, and every simple baseline score far below it.

## Not fixed / not included (stated plainly)

- **Model extraction** (the paper's stated Cora weakness, OVA 50%) and **overwriting** are not
  scored. A 1,500-epoch surrogate per model would make the CPU hidden test heavy (today about
  4 minutes per submission).
- **Scale-downs:** the hidden test fine-tunes 12 of the 50 models (paper: all 50) and uses 30
  independent models (paper: 50). The S.T.M. setting is out of scope (the trigger graph is
  fixed to Cora).
- **FPR is a gate, not a ranked metric**: it is 0 for every non-failed submission, so it cannot
  rank.
- The old red-team scripts (`redteam/run_all.sh`, `redteam/lib/`, `redteam/check_*`,
  `redteam/shortcut_*`) target the old artifact interface. They are kept as the record and do
  not run against the new interface. Their replacements are in `redteam/hardening/`.
- The visible evaluator loads only its 25 models: a submission missing other models passes it
  but fails the hidden test (by design).
- `validate.py` passes. It warns about the two one-off fixture builders (`eval/*/build_reference.py`
  use seeded RNGs); the evaluators themselves only read submissions.
