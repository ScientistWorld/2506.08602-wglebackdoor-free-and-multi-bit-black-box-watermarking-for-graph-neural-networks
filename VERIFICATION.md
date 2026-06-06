# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The claimed milestone is justified: the saved scores show successful black-box ownership verification on the Cora transductive benchmark, with the protected model accepted, independent models rejected, and task accuracy close to the unprotected reference model.

## Issues Found

- **Minor:** `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md` described robustness experiments that are present only as reference context, not in current `scores.json`.
- **Minor:** The default method path included unvalidated robustness attack artifacts. That could make a fresh reproduction produce a broader score surface than the current validated `core_claim` scores.
- **Cosmetic:** The public data loader docstrings included method-specific wording even though the loader itself is method-independent.
- **Minor:** `validate.py` warns that `eval/train` and `eval/test` use deterministic random slicing. Manual inspection confirms both evaluators read the method artifact and only split existing saved outputs; they do not rerun the method.
- **Note:** Existing unrelated root changes in `README.md`, `manifest.json`, and `trajectory/` were present before verification and were left untouched.

## Fixes Applied

- Trimmed current `TARGETS.md` and `EXPERIMENTS.md` to match the single reproduced experiment in `scores.json`.
- Removed method-specific wording from data loader docstrings.
- Made robustness attack artifact generation opt-in by default, preserving the validated core reproduction path while keeping optional extension code available for future managed runs.
- Updated `PROGRESS.md` to remove stale queued-job language and clearly state that robustness artifacts are future work, not part of the claimed milestone.
- Verified every URL used by `scripts/download.sh`; all Planetoid Cora raw files returned HTTP 200.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can run the packaged method and evaluator, and from-scratch agents get a method-agnostic problem statement, data loader, evaluation contract, constraints, and direction. The current gym scores one core experiment; robustness experiments remain in `reference.json` as paper context but are not active scored targets until reproduced.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: only the Cora transductive core ownership-verification claim is reproduced; robustness and broader dataset/model matrices are future work.
