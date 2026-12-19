# Brain age from healthy brains (CNN trained on CDR 0 subjects only)

| seed | MAE healthy (years) | r healthy | corrected gap at >= 60: CDR 0 / CDR >= 0.5 | difference [95% CI] | AUROC gap | AUROC age | age+gap | age+nWBV | age+nWBV+gap |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 6.7 | 0.934 | +0.6 / +2.3 | +1.8 [-0.5, +4.2] | 0.564 | 0.465 | 0.532 | 0.737 | 0.732 |
| 1 | 7.1 | 0.924 | +0.4 / +2.9 | +2.5 [+0.2, +4.9] | 0.577 | 0.398 | 0.535 | 0.736 | 0.731 |
| 2 | 6.5 | 0.937 | +0.5 / +2.0 | +1.5 [-0.7, +3.8] | 0.551 | 0.464 | 0.532 | 0.742 | 0.739 |

Gap in years (corrected, out-of-fold). AUROC columns: age >= 60 subjects, logistic regressions cross-validated on the outer subject folds.