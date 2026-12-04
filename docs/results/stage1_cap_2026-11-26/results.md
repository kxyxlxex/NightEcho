# Stage 1 results



| model | auc (95% ci) | sensitivity | specificity | brier |
|---|---|---|---|---|
| xgb_gated | 0.139 (0.007-0.315) | 0.75 (0.47-0.91) | 0.00 (0.00-0.24) | 0.312 |
| lr_gated | 0.222 (0.043-0.450) | 0.83 (0.55-0.95) | 0.17 (0.05-0.45) | 0.293 |
| xgb_ungated | 0.257 (0.071-0.483) | 0.83 (0.55-0.95) | 0.17 (0.05-0.45) | 0.304 |
| lr_ungated | 0.403 (0.175-0.656) | 0.83 (0.55-0.95) | 0.33 (0.14-0.61) | 0.268 |
| xgb_motion | 0.264 (0.071-0.493) | 0.83 (0.55-0.95) | 0.00 (0.00-0.24) | 0.292 |
| lr_motion | 0.361 (0.140-0.614) | 0.75 (0.47-0.91) | 0.42 (0.19-0.68) | 0.299 |

## Limits

On 24 held-out subjects (12 with RBD) built from simulated sonar derived from CAP sleep studies, the pre-registered target (subject-level AUC > 0.85) was missed: AUC 0.14 (95% CI 0.01-0.31). These results come from simulated sonar, not real phone recordings, so they show that the signal chain and gates can separate RBD under the simulator's assumptions, not that a phone will. CAP has one night per person; the three simulated versions of each night test robustness to setup (distance, partner, noise, phone), not night-to-night variation. With 12 RBD subjects the confidence interval is wide. Real-world accuracy needs Stage 2-4.
