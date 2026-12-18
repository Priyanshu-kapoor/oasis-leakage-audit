# Incremental value of the CNN over age + nWBV (age60_models)

AUROC of subject-level logistic regressions cross-validated on each run's subject folds. Gain CI: paired bootstrap over subjects (2000); p: permutation of the CNN score (1000).

| run | subjects | AUROC age+nWBV | AUROC CNN alone | AUROC age+nWBV+CNN | gain [95% CI] | permutation p |
|---|---|---|---|---|---|---|
| resnet18_subject_level_age60_binary_s0 | 166 | 0.742 | 0.617 | 0.732 | -0.009 [-0.020, +0.001] | 0.788 |
| resnet18_subject_level_age60_binary_s1 | 166 | 0.748 | 0.670 | 0.747 | -0.001 [-0.027, +0.021] | 0.234 |
| resnet18_subject_level_age60_binary_s2 | 166 | 0.748 | 0.641 | 0.747 | -0.001 [-0.017, +0.014] | 0.287 |