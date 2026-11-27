# Stage 1b analysis plan: the RBD-trap fix

**Status: final, 2026-11-26.** Written after the Stage 1 results and made
final, in a commit of its own, before any Stage 1b run on CAP data; that
commit is the pre-registration. After any Stage 1b result is seen, do not
edit this file: record changes as dated amendments at the bottom. Posting it
on OSF adds a public timestamp.

- Splits file and lock: `data/metadata/splits_stage1b.json`, sha-256
  `d95808aa0530087d562e5f3f0ab6a17b7e3006b2efa2751d5f199eb1a3f4bec8` in
  `splits_stage1b.lock`. The run refuses to start if the file no longer matches.
- Cohort: exactly Stage 1's 24 subjects (12 RBD, 12 non-RBD: 1 control, 3
  insomnia, 1 NFLE, 4 PLM, 3 SDB) and the same 72 simulated night versions and
  feature files. Nothing is re-simulated.

## Why Stage 1b, and what it can and cannot show

Stage 1 missed its target (AUC 0.14, 95% CI 0.01-0.31;
[`docs/results/stage1_cap_2026-11-26`](results/stage1_cap_2026-11-26/README.md)).
The diagnostics pointed to the "RBD trap" from the proposal's risk table: 9 of
12 RBD subjects ended with a gated index of 0, because movement in REM made
those epochs look like wake to the stager, so the REM gate removed exactly the
events it was meant to keep. Stage 1b tests a fix aimed at that mechanism.

**The cohort is not blind.** The fix was designed after seeing Stage 1's
results on these same 24 subjects. A pass would show that the fix works in
simulation on this cohort. It would not be a confirmatory result:
confirmation needs subjects who played no part in the design (MESA, or the
clinical partner in Stage 4). A miss is informative on its own terms.

What informed the design: Stage 1's published outputs (summary, per-fold gated
indices, REM threshold choices) and the exploratory staging check (REM recall
by group). No Stage 1b code has been run on CAP data. The parameters below
come from physiology and the proposal, and were checked only on synthetic
nights (see "Development checks").

## Changes from Stage 1

1. **Context gate** (`rbd/gates.py`, `gate_probs`). Each epoch also gets the
   mean stage probabilities of the quiet epochs (recorded, no movement burst)
   within +-10 epochs (+-5 minutes), and the gate uses the more REM-like of its
   own and the context values: the higher REM probability and the lower wake
   probability. REM periods last about 10-40 minutes, so a 5-minute window
   around an RBD movement mostly lies inside the same REM period. Taking the
   more REM-like of the two means the context can only add REM evidence. This
   matters because REM packed with movement may have few quiet epochs, and
   those may lie outside it. At least 3 quiet epochs are needed; otherwise the
   epoch keeps its own values.
2. **Fixed REM threshold.** tau = 0.5 on temperature-scaled probabilities, with
   no per-fold choice. In Stage 1 the chosen tau swung between 0.2 and 0.7.
3. **Quiet-context stager features** (`features/context.py`,
   `quiet_context_features`). Six columns summarise breathing over the quiet
   epochs within +-10 epochs: quiet share, median breath-interval variability,
   median regularity, breathing-rate spread, depth variability, and rate
   relative to the night. They are added to Stage 1's gradient-boosted stager,
   whose settings are otherwise unchanged. This gives the stager the
   surrounding minutes even when its own epoch is corrupted by movement.
4. **Staging-free index** (`rbd/index.py`, `whole_night_features`): the
   proposal's fallback when REM detection is too weak. It counts sleeper-zone
   movements (range gate) per recorded hour, excluding movements in a periodic
   leg-movement series (AASM: at least 4 movements, 5-90 s apart) and movements
   starting within 10 s after a breathing disturbance.
5. **Evaluation.** 10 repeats of stratified 4-fold cross-validation over
   subjects replace leave-one-subject-out. Each fold holds out 6 subjects
   (3 RBD, 3 non-RBD), and 4 stratified inner folds sit inside each training
   set. All versions of a subject stay on one side. Each subject's score is
   the mean of its 10 held-out scores. Leave-one-out AUC was biased and very
   variable at this size (Stage 1 permutation null: mean 0.46, 90% range
   0.19-0.72).
6. **The primary score needs no classifier**: the subject's median nightly
   RBD index over valid nights (all nights if none is valid). Stage 1's
   primary was an XGBoost classifier on 9 features fitted on 23 subjects.

## Primary outcome

Subject-level AUC, RBD versus non-RBD, of the averaged primary score
`index_qc_context_tau`: the quiet-context stager with the context gate at
tau = 0.5.

- Pass rule: AUC > 0.85 (Stage 1's target).
- Uncertainty: 95% percentile bootstrap CI over subjects (2,000 resamples,
  seed 0), and a one-sided permutation p-value for AUC > 0.5 (10,000 label
  shuffles of the averaged scores, seed 0). The mean and range of the
  per-repeat AUCs are reported alongside.
- Reading, set in advance: **met** if AUC > 0.85; **signal, target missed** if
  AUC <= 0.85 but the CI's lower bound is above 0.5; **no detectable signal**
  otherwise. At AUC 0.85 with 12 + 12 subjects, the 95% CI half-width is about
  0.16 (Hanley-McNeil).

## Secondary outcomes

These are pre-specified, reported without correction for multiple
comparisons, and labelled as secondary.

1. **Does the context gate help?** The primary against the same stager with
   Stage 1's own-epoch gate at tau = 0.5 (`index_qc_own_tau`); DeLong test.
2. **Do the quiet-context features help?** The primary against Stage 1's
   stager with the context gate (`index_base_context_tau`); DeLong test.
3. **Staging-free fallback.** AUC of `wn_index`, and a DeLong test against
   the primary.
4. **Sensitivity analyses.** (a) The context gate with a per-night threshold
   (the most REM-like 20% of detected sleep counts as REM:
   `index_qc_context_share`), which does not depend on the stager's
   calibration. 20% is a typical adult REM share, but on nights with less REM
   it lets NREM movements through. (b) Stage 1's stager and gate at fixed tau
   (`index_base_own_tau`), for reference.
5. **Screening operating point.** L2 logistic regression on the primary index,
   `wn_index` and `wn_periodic_frac`, class weighted, with Platt scaling and
   the >= 90% sensitivity threshold set on inner folds (as in Stage 1). A
   subject counts as referred when referred in at least half of the repeats.
   Report sensitivity and specificity with Wilson 95% CIs, and referred mimics
   by group.
6. **Staging and the trap.** For both stagers: Cohen's kappa (mean over
   repeats) and REM recall. Also the share of scored REM epochs, overall and
   with movement, that the REM gate accepts with the epoch's own probabilities
   and with the context gate, in RBD subjects and in the others. Finally, the
   share of non-REM epochs with movement that the gate accepts (false
   acceptance).
7. **Reference: age alone** (AUC of age as the score, not a model). A sonar
   score that does not beat age alone adds nothing for screening on its own.

All tests are two-sided at alpha = 0.05 except the primary permutation test,
which is one-sided as stated.

## Settings fixed in advance

- Stager: gradient-boosted trees as in Stage 1 (300 trees, depth 5, learning
  rate 0.05, class weighted, seed 0). The temperature is fitted on inner-fold
  out-of-fold logits; training subjects' night features come from those
  out-of-fold probabilities.
- Context window: +-10 epochs with at least 3 quiet epochs. Quiet means
  recorded with no movement burst touching the epoch. Detected sleep is wake
  probability < 0.5 after the context step.
- Valid night: as in Stage 1 (at least 4 h of detected sleep, with the
  sleeper's bin locked for at least 80% of it).
- Pause and range gates: as in Stage 1.
- Every fitted part (both stagers, both temperatures, the classifier) is
  recorded in a leakage audit, which must show no held-out subject.

## What happens next, set in advance

- **Met:** port the context gate to the phone (`RbdNight.kt`, with a parity
  test), train the final model on all 24 subjects with these settings, and
  plan confirmation on new subjects. Do not claim screening accuracy from
  Stage 1b.
- **Signal, target missed:** keep the fix. More subjects are the bottleneck
  (MESA for staging, Stage 4 for RBD nights).
- **No detectable signal:** if the staging-free index does better than the
  primary, make it the default night summary. Report that sonar-derived REM
  staging on this cohort is too weak for a REM-gated index.

## Known limits, stated before results

- The cohort is not blind (see above).
- There are only 24 subjects, so uncertainty stays large.
- All signals are simulated sonar. The synthetic generator does not reproduce
  the trap: there, the own-epoch gate accepts 86% of RBD REM epochs with
  movement. So development checks can show the fix does no harm, but not that
  it helps.
- The context gate cannot rescue REM that the stager misses in quiet epochs
  too. Stage 1 REM recall was 0.34 overall.
- The CNN-BiLSTM stager is not part of Stage 1b, because the nested grid
  needs GPU time. See the Stage 1 README for the pre-training results.

## Development checks (synthetic nights only, before this plan)

- Constructed nights (`tests/test_rbd_modules.py`, `ContextGateTests`):
  movements inside REM whose own epoch looks like wake are all dropped by the
  own-epoch gate and all kept by the context gate. Periodic movements in NREM
  are dropped by both. With REM packed with movement, the context gate keeps
  everything the own-epoch gate keeps.
- Synthetic demo cohort (21 subjects, 6 RBD, 2 versions, 3 repeats):
  - Primary AUC 0.98, own-epoch gate 0.98, staging-free index 0.88.
  - The context gate accepted 0.86 of RBD REM epochs with movement (own-epoch
    gate 0.86) and 0.06 of non-REM epochs with movement (own-epoch gate 0.06).
  - A first version of the gate used the context alone and lowered REM recall
    on RBD movement epochs from 0.87 to 0.67, because synthetic RBD REM is
    packed with movement. That led to the "more REM-like of the two" rule
    above.
- Age alone gave AUC 0.93 on the synthetic cohort, because the generator draws
  ages by group. That is why age is reported as a reference.

## Run commands

```
nightecho stage1b --jobs 2          # uses the locked splits_stage1b.json
nightecho report-1b                 # summary.json, results.md, subjects_averaged.csv
```

## Amendments

### 2026-11-26, during the run (no change to the analysis)

The first attempt stopped after 17 of 40 folds: a worker was killed because
the data caches kept every fold's nights in memory. The fix (commit e8afe2c)
clears the caches at the start of each fold and changes no computation; fold
r00_f0 rerun with it matched the saved fold exactly, and the run resumed from
the saved folds. After the crash, the run script went on to the report step
and printed an interim primary AUC (0.56 on 17 folds), which was seen before
the remaining folds ran. Nothing in this plan or in code that affects results
changed afterwards. Results:
[`docs/results/stage1b_cap_2026-11-26`](results/stage1b_cap_2026-11-26/README.md).
