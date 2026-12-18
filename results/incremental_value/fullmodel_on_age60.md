# Incremental value of the CNN over age + nWBV (fullmodel_on_age60)

AUROC of subject-level logistic regressions cross-validated on each run's subject folds. Gain CI: paired bootstrap over subjects (2000); p: permutation of the CNN score (1000).

| run | subjects | AUROC age+nWBV | AUROC CNN alone | AUROC age+nWBV+CNN | gain [95% CI] | permutation p |
|---|---|---|---|---|---|---|
| resnet18_subject_level_binary_s0 | 166 | 0.737 | 0.660 | 0.741 | +0.005 [-0.014, +0.022] | 0.114 |
| resnet18_subject_level_binary_s1 | 166 | 0.736 | 0.661 | 0.734 | -0.002 [-0.017, +0.012] | 0.355 |
| resnet18_subject_level_binary_s2 | 166 | 0.742 | 0.689 | 0.745 | +0.002 [-0.035, +0.037] | 0.138 |