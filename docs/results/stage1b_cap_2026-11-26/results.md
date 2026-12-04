# Stage 1b results

24 subjects (12 RBD), 10 repeats of stratified 4-fold cross-validation; leakage checks passed.

## Primary outcome

| | value |
|---|---|
| AUC, rbd index, quiet-context stager, context gate (tau 0.5) [primary] | **0.56** (95% bootstrap CI 0.32-0.79) |
| per-repeat AUC, mean (range) | 0.55 (0.51-0.60) |
| permutation p (one-sided, AUC > 0.5) | 0.3274 |
| target | > 0.85 |
| verdict | **missed** |

## Secondary scores

| score | AUC (95% bootstrap CI) | per-repeat mean (range) |
|---|---|---|
| rbd index, quiet-context stager, context gate (tau 0.5) [primary] | 0.56 (0.32-0.79) | 0.55 (0.51-0.60) |
| rbd index, quiet-context stager, context gate (most rem-like 20% of sleep) | 0.51 (0.28-0.74) | 0.51 (0.48-0.55) |
| rbd index, quiet-context stager, own-epoch gate (tau 0.5) | 0.56 (0.32-0.78) | 0.54 (0.51-0.59) |
| rbd index, stage 1 stager, context gate (tau 0.5) | 0.47 (0.24-0.71) | 0.47 (0.40-0.54) |
| rbd index, stage 1 stager, own-epoch gate (tau 0.5) | 0.46 (0.23-0.71) | 0.46 (0.39-0.51) |
| whole-night movement index (no staging) | 0.49 (0.25-0.74) | 0.49 (0.49-0.49) |
| logistic regression: primary index + whole-night index + periodic share | 0.33 (0.12-0.57) | 0.41 (0.30-0.51) |

Age alone (reference, not a model): AUC 0.69.

## Comparisons (DeLong)

- context gate vs own epoch gate: 0.56 vs 0.56, difference +0.00, p = 1.00
- quiet context stager vs stage1 stager: 0.56 vs 0.47, difference +0.09, p = 0.02
- primary vs whole night index: 0.56 vs 0.49, difference +0.06, p = 0.35

## Screening operating point (logistic regression)

- sensitivity 1.00 (95% CI 0.76-1.00), specificity 0.00 (95% CI 0.00-0.24)
- referred mimics: control 1/1, insomnia 3/3, nfle 1/1, plm 4/4, sdb 3/3

## Staging and the RBD trap

Share of scored epochs the REM gate accepts (p_rem >= 0.5 in detected sleep), with the epoch's own probabilities / with the context gate. Higher is better for REM epochs, lower for the rest.

| stager | kappa | REM recall (argmax) | RBD: REM epochs | RBD: REM epochs with movement | others: REM epochs with movement | all: non-REM epochs with movement |
|---|---|---|---|---|---|---|
| base | 0.20 | 0.30 | 0.09 / 0.10 | 0.09 / 0.10 (n=13850) | 0.13 / 0.15 (n=6360) | 0.06 / 0.07 (n=134140) |
| qc | 0.24 | 0.33 | 0.14 / 0.15 | 0.13 / 0.14 (n=13850) | 0.20 / 0.21 (n=6360) | 0.07 / 0.07 (n=134140) |
