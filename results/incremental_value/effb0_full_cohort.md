# Incremental value of the CNN over age + nWBV (effb0_full_cohort)

AUROC of subject-level logistic regressions cross-validated on each run's subject folds. Gain CI: paired bootstrap over subjects (2000); p: permutation of the CNN score (500).

| run | subjects | AUROC age+nWBV | AUROC CNN alone | AUROC age+nWBV+CNN | gain [95% CI] | permutation p |
|---|---|---|---|---|---|---|
| effb0_subject_level_binary_s0 | 347 | 0.895 | 0.850 | 0.894 | -0.001 [-0.005, +0.002] | 0.481 |
| effb0_subject_level_binary_s1 | 347 | 0.894 | 0.870 | 0.893 | -0.001 [-0.009, +0.006] | 0.591 |
| effb0_subject_level_binary_s2 | 347 | 0.895 | 0.874 | 0.897 | +0.002 [-0.005, +0.008] | 0.104 |