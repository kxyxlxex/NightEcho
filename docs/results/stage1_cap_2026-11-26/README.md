# Stage 1 results: CAP simulation benchmark (run 2026-11-26)

Pre-registered in [`docs/analysis_plan.md`](../../analysis_plan.md) (committed
before the run, with dated amendments made before any result). Splits locked in
`data/metadata/splits.json` (sha-256 in `splits.lock`). Leakage checks passed
in all 24 folds.

## Cohort

24 CAP subjects (12 RBD, 12 non-RBD: 1 control, 3 insomnia, 1 NFLE, 4 PLM,
3 SDB), 3 simulated sonar versions each (72 nights). See
`data/metadata/cohort.csv` and [the data card](../../data-card-generated.md)
for every exclusion and its reason.

## Primary outcome (target missed)

| | value |
|---|---|
| Subject-level AUC, `xgb_gated` (gradient-boosted stager) | **0.14** (95% bootstrap CI 0.01-0.31) |
| Target | > 0.85 |
| Verdict | **missed** |

## Secondary outcomes and comparisons

| model | AUC (95% CI) | sensitivity | specificity |
|---|---|---|---|
| xgb_gated (primary) | 0.14 (0.01-0.31) | 0.75 | 0.00 |
| lr_gated | 0.22 (0.04-0.45) | 0.83 | 0.17 |
| xgb_ungated | 0.26 (0.07-0.48) | 0.83 | 0.17 |
| lr_ungated | 0.40 (0.17-0.66) | 0.83 | 0.33 |
| xgb_motion (motion-only baseline) | 0.26 (0.07-0.49) | 0.83 | 0.00 |
| lr_motion | 0.36 (0.14-0.61) | 0.75 | 0.42 |

- Full model vs motion-only (DeLong): difference -0.13, p = 0.32.
- Gates on mimic subjects (exact McNemar): 11 false positives with gates, 9
  without, p = 0.50; objective O4 not met.
- Sleep staging on held-out subjects: Cohen's kappa 0.21 (RBD 0.20, mimics
  0.21, healthy 0.21); recall wake 0.61, NREM 0.56, REM 0.34.
- Simulator sanity check (step 2.7): 13 of 20 randomly drawn night versions
  pass (46 of 72 overall); breathing shape matches within epochs on 71 of 72
  (per-epoch median r >= 0.95). See `sanity_cap*.csv`.

All numbers come from `summary.json`; per-subject risks are in
`subjects_held_out.csv` and each fold's details in `folds/`.

## Likely reasons

1. **Sleep staging from sonar-derived breathing is too weak** (kappa 0.21, REM
   recall 0.34). The REM gate depends on it. This is the proposal's top-rated
   risk ("REM detection is weak, especially in RBD").
2. **The REM gate removes the RBD events.** 9 of 12 RBD subjects end with a
   gated index of 0: movement in REM makes those epochs look like wake to the
   stager (the "RBD trap", step 4.6), so their events fail the gate, while PLM,
   SDB and insomnia subjects keep many movement events (ins8, plm10, sdb2).
   The REM threshold chosen inside each fold swung between 0.2 and 0.7.
3. **Small cohort and leave-one-out bias.** With 24 subjects, AUC under
   leave-one-out is biased downward and very variable when the signal is weak.
   Exploratory permutation check (not pre-registered,
   `exploratory_loo_permutation.json`): with labels shuffled, the
   leave-one-out AUC of a logistic model on the held-out subject features
   averages 0.46 with a 90% range of 0.19-0.72. An AUC of 0.14 therefore means
   "no detectable signal", not "reversed signal".

## Next steps (in order)

1. Run the pre-specified secondary analysis: the CNN-BiLSTM stager pre-trained
   on simulated PhysioNet 2018 nights (`nightecho download-p18`, about 27 GB for
   200 nights, needs approval) on a GPU notebook (`notebooks/stage1_gpu.ipynb`).
2. Turn on the step 4.6 features against the RBD trap (`--nn-extra`: breathing
   irregularity and time since the last REM-like period) and check REM recall
   in RBD subjects before anything else.
3. For the next pre-registration: fix the REM threshold in advance instead of
   choosing it per fold, and evaluate the subject-level classifier with
   repeated stratified 4-fold cross-validation (still grouped by subject),
   which is less biased than leave-one-out at this sample size.
4. More subjects: MESA (NSRR request) for staging; RBD numbers in CAP are
   fixed, so a clinical partner (Stage 4) is the real route to more RBD nights.

Steps 2 and 3 are now drafted as Stage 1b (context gate, fixed tau,
quiet-context stager features, staging-free fallback, repeated 4-fold):
[`docs/analysis_plan_stage1b.md`](../../analysis_plan_stage1b.md). Result: AUC
0.56 (95% CI 0.32-0.79), no detectable signal; see
[Stage 1b results](../stage1b_cap_2026-11-26/README.md). Its staging counts
also show that reason 2 above is not the main mechanism: in RBD subjects the
REM gate misses REM epochs without movement as often as those with movement,
so weak REM detection itself (reason 1) is what removes the events.

## Exploratory follow-up: pre-training (not pre-registered)

The secondary stager was pre-trained on simulated sonar from 200 PhysioNet
2018 nights (`models/stager_pretrained.pt`; held-out PhysioNet kappa 0.34,
REM recall 0.69). Staging on the same 24 CAP subjects, 4 folds grouped by
subject (`staging_check_*.json`):

| stager | kappa | REM recall | REM recall, RBD | REM recall, healthy |
|---|---|---|---|---|
| gradient-boosted (Stage 1) | 0.21 | 0.34 | 0.29 | 0.34 |
| CNN-BiLSTM from scratch | 0.13 | 0.35 | 0.30 | 0.61 |
| CNN-BiLSTM pre-trained, no fine-tuning | 0.17 | 0.37 | 0.30 | 0.50 |
| CNN-BiLSTM pre-trained + fine-tuned | 0.22 | 0.35 | 0.25 | 0.75 |

Pre-training helps the network (kappa 0.13 to 0.22) but only matches the
gradient-boosted stager, so the full pre-registered secondary grid (about 60
CPU hours) is unlikely to change the Stage 1 verdict. The clearest finding is
the RBD trap itself: REM recall is 0.75 in the healthy subject but 0.25 in RBD
subjects. The next fix should target it directly (step 4.6 features, a REM gate
that does not depend on low movement, or a whole-night movement index as the
proposal's fallback), followed by a new pre-registration.

No CAP-trained model was exported to the phone: `nightecho final-model` should
be run only after a Stage 1 run meets its target.
