# Stage 1 analysis plan (step 7.3)

**Status: committed 2026-11-26, before any Stage 1 run on CAP data. Do not
edit it after seeing results; record any change as a dated amendment at the
bottom. Posting this file on OSF adds a public timestamp.**

- Date committed: 2026-11-26
- Splits file and lock: `data/metadata/splits.json`, sha-256 in `splits.lock` (`nightecho splits --lock`)
- Records downloaded: the 31 non-narcolepsy CAP records whose headers have a
  clearly labelled chest belt (Kyle's header audit, 2026-11-01).
- Cohort: the records marked `include` in `data/metadata/cohort.csv`
  (`nightecho cohort`), with every exclusion and reason in the data card. A
  record is included when it has (1) a chest belt that is clipped in at most
  20% of epochs, spans at least 10 digital counts per epoch (median) and, when
  an abdomen belt exists, agrees with it (median band correlation >= 0.5);
  (2) at least one usable leg EMG: labelled tibialis, or a generic DX/SX
  channel that a team member approved from `data/metadata/leg_channel_evidence.csv`
  and recorded in `data/metadata/channel_overrides.csv`, with valid calibration
  and clipping in at most 20% of epochs; and (3) no exclusion recorded in
  `data/metadata/qc_decisions.csv` (Kyle's n8, sdb1 and nfle25 reviews).
- Three simulated versions per night (`nightecho simulate --versions 3 --cohort ...`).

## Primary outcome

Subject-level area under the ROC curve (AUC) for RBD versus non-RBD, from the
full model (`xgb_gated`: XGBoost on gated night features), on held-out
subjects under leave-one-subject-out. Each subject's risk is scored once, by
a model that never saw any of that subject's simulated versions.

- Pass rule: AUC > 0.85.
- Uncertainty: 95% percentile bootstrap CI, 2,000 resamples of subjects (seed 0).

## Secondary outcomes

1. Sensitivity and specificity at the pre-set threshold, with Wilson 95% CIs.
   The threshold is chosen on inner folds only, as the highest calibrated risk
   that keeps at least 90% sensitivity.
2. False-positive rate in each mimic group (periodic leg movements,
   sleep-disordered breathing, nocturnal frontal lobe epilepsy, insomnia).
3. Calibration: Brier score and a reliability table and plot (5 equal-count bins).
4. Sleep staging: Cohen's kappa, recall per stage and confusion matrices for
   the RBD, mimic and healthy groups (wake, NREM, REM).
5. RBD trap check: REM recall in RBD subjects compared with the others.

## Comparisons

1. Full model against the motion-only baseline (`xgb_motion`: whole-night
   movement features and age, no staging or gates): DeLong test for the AUC
   difference and a paired Wilcoxon signed-rank test on per-subject Brier scores.
2. Gates (objective O4): the same model with and without gates
   (`xgb_ungated` counts every candidate event per hour of detected sleep), on
   the mimic subjects only. Exact McNemar test on false positives. Pass if
   there are fewer false positives with gates and p < 0.05.

All tests are two-sided at alpha = 0.05. No correction for multiple
comparisons is applied to the two pre-specified comparisons; anything else is
labelled exploratory.

## Model settings fixed in advance

- Primary stager: gradient-boosted trees on the epoch features (proposal step
  4.1), class weighted, 300 trees, depth 5, learning rate 0.05; temperature
  scaling fitted on inner-fold out-of-fold logits. Chosen as primary because
  the full neural grid (3,708 fits) needs GPU time and a pre-training set that
  is not yet downloaded; the decision was made before any CAP result.
- Secondary stager (run on a GPU notebook when available, reported
  separately): CNN + bidirectional LSTM, 120-epoch windows with 50% overlap,
  class-weighted cross-entropy, pre-trained on simulated PhysioNet 2018 or MESA
  nights; inner grid of 3 learning rates (1e-3, 3e-4, 1e-4) x 3 freeze depths
  (none, CNN, CNN + fusion), chosen by inner-fold kappa.
- REM gate threshold tau: chosen on training subjects only from
  {0.2, 0.3, ..., 0.7} by the AUC of the raw nightly index.
- RBD classifiers: L2 logistic regression and XGBoost (200 trees, depth 2),
  class weighted, Platt scaling on 4 stratified inner folds.
- Valid night: at least 4 h of detected sleep with the sleeper's bin locked
  at least 80% of it.

## Known limits, stated before results

- CAP has one night per person; the 3 simulated versions test robustness to
  setup, not night-to-night variation.
- The header audit found that many CAP records lack clearly labelled chest or
  leg channels, so the analysed cohort may be much smaller than 103 and the
  RBD group smaller than 22. The final numbers come from `cohort.csv`.
- Results are from simulated sonar and do not establish real-phone accuracy.

## Amendments

(none yet)
