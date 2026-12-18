# Incremental value of the CNN over age + nWBV (full_cohort)

AUROC of subject-level logistic regressions cross-validated on each run's subject folds. Gain CI: paired bootstrap over subjects (2000); p: permutation of the CNN score (1000).

| run | subjects | AUROC age+nWBV | AUROC CNN alone | AUROC age+nWBV+CNN | gain [95% CI] | permutation p |
|---|---|---|---|---|---|---|
| resnet18_subject_level_binary_s0 | 347 | 0.895 | 0.875 | 0.897 | +0.002 [-0.008, +0.011] | 0.094 |
| resnet18_subject_level_binary_s1 | 347 | 0.894 | 0.865 | 0.894 | -0.001 [-0.006, +0.005] | 0.458 |
| resnet18_subject_level_binary_s2 | 347 | 0.895 | 0.875 | 0.900 | +0.005 [-0.007, +0.015] | 0.029 |