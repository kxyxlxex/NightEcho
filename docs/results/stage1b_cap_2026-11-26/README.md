# Stage 1b results: the RBD-trap fix on the CAP simulation benchmark (run 2026-11-26)

Pre-registered in [`docs/analysis_plan_stage1b.md`](../../analysis_plan_stage1b.md)
(made final in commit 92c0662 before the run). Splits locked in
`data/metadata/splits_stage1b.json`; the run recorded the same sha-256
(`config.json`). Leakage checks passed in all 40 folds. The cohort is not
blind (see the plan), so even a pass would not have been confirmatory.

## Primary outcome: no detectable signal

| | value |
|---|---|
| Subject-level AUC, RBD index with the quiet-context stager and the context gate (tau 0.5) | **0.56** (95% bootstrap CI 0.32-0.79) |
| Per-repeat AUC, mean (range over 10 repeats) | 0.55 (0.51-0.60) |
| Permutation p, one-sided for AUC > 0.5 | 0.33 |
| Target | > 0.85 |
| Verdict | **missed**; the CI includes 0.5, so the reading set in advance is "no detectable signal" |

## Secondary outcomes

| score | AUC (95% CI) |
|---|---|
| primary (quiet-context stager, context gate) | 0.56 (0.32-0.79) |
| quiet-context stager, Stage 1's own-epoch gate | 0.56 (0.32-0.78) |
| Stage 1 stager, context gate | 0.47 (0.24-0.71) |
| Stage 1 stager, own-epoch gate | 0.46 (0.23-0.71) |
| context gate with a per-night threshold (most REM-like 20% of sleep) | 0.51 (0.28-0.74) |
| whole-night movement index (no staging) | 0.49 (0.25-0.74) |
| logistic regression (primary index + whole-night index + periodic share) | 0.33 (0.12-0.57) |
| **age alone (reference, not a model)** | **0.69** |

- **The context gate changed nothing:** 0.56 vs 0.56 (DeLong p = 1.00).
- **The quiet-context stager features helped a little:** index AUC 0.56 vs
  0.47 with Stage 1's stager (DeLong p = 0.02). Staging kappa rose from 0.20
  to 0.24 and REM recall from 0.30 to 0.33. Both are still far from useful.
- **The staging-free fallback** does not beat the primary (0.49 vs 0.56,
  p = 0.35). Under the plan's rule it does not become the default.
- **Screening operating point:** the >= 90% sensitivity rule refers everyone
  (sensitivity 1.00, specificity 0.00; all 12 mimics referred).
- **Age alone separates the groups better than any sonar score** in this
  cohort.

All numbers come from `summary.json`. Per-subject averaged scores are in
`subjects_averaged.csv`, and each fold's details are in `folds/`.

## What this says about the RBD trap

The fix assumed that movement corrupts its own epoch, so the stager calls REM
with RBD movement wake. The staging counts show that this is not the main
problem on this cohort:

| quiet-context stager | RBD subjects | other subjects |
|---|---|---|
| scored REM epochs the REM gate accepts, own epoch / with context | 0.14 / 0.15 | 0.19 / 0.21 |
| same, REM epochs with movement only | 0.13 / 0.14 | 0.20 / 0.21 |
| detected REM per night (median) | 0.38 h | 0.64 h |

REM epochs without movement are missed just as often as REM epochs with
movement. In RBD subjects the stager rarely reaches a REM probability of 0.5
at all, so no gate placed after it can recover the events. The context step
adds 1-2 points. The bottleneck is REM detection from sonar breathing
(kappa 0.24), which is worse in RBD subjects than in the others. The
RBD indices overlap completely with the mimics' (RBD 0-169 events per REM
hour; insomnia, PLM and SDB subjects reach 61-73).

This confirms the proposal's top-rated risk ("REM detection is weak,
especially in RBD"), now measured with a fixed threshold and less biased
cross-validation. The likely reasons are open: older subjects, the RBD
disease process itself, or a breathing-only stager missing what makes REM
REM. None of these was tested here.

## Run notes

- The first attempt stopped after 17 of 40 folds when a joblib worker was
  killed. The data caches lived on the class, so each worker kept every
  fold's nights in memory. The fix (commit e8afe2c) clears the caches at the
  start of each fold and changes no computation. Fold r00_f0, rerun with the
  fixed code, matched the saved one exactly, and the run resumed from the
  saved folds.
- After the crash, the run script went on to the report step and printed an
  interim primary AUC of 0.56 on the 17 finished folds. I saw it before the
  remaining 23 folds ran. Nothing that affects results changed afterwards.
  Both facts are recorded as an amendment in the plan.

## What happens next (set in advance)

Under the plan's "no detectable signal" rule: report that sonar-derived REM
staging on this cohort is too weak for a REM-gated index. The staging-free
index did not do better, so the REM-gated index stays the documented design,
but no model is exported to the phone. Better REM detection from sonar
breathing, checked on data with more REM-labelled nights (MESA), comes before
any further RBD test. New RBD subjects (Stage 4) are needed for anything
confirmatory.
