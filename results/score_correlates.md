# What the CNN subject score correlates with (Spearman rho; out-of-fold scores)

| run | group | n | rho with nWBV | rho with age | rho with MMSE |
|---|---|---|---|---|---|
| resnet18_subject_level_binary_s0 | all | 347 | -0.83 | +0.79 | -0.39 (n=200) |
| resnet18_subject_level_binary_s0 | CDR 0 | 266 | -0.74 | +0.74 | -0.18 (n=119) |
| resnet18_subject_level_binary_s0 | CDR >= 0.5 | 81 | -0.31 | +0.06 | -0.19 (n=81) |
| resnet18_subject_level_binary_s0 | age >= 60 | 166 | -0.56 | +0.30 | -0.27 (n=166) |
| resnet18_subject_level_binary_s0 | CDR 0, age >= 60 | 85 | -0.61 | +0.46 | -0.10 (n=85) |
| resnet18_subject_level_binary_s0 | partial r(score, label | age, nWBV) | 347 | +0.13 (partial) | | |
| resnet18_subject_level_binary_s1 | all | 347 | -0.79 | +0.78 | -0.48 (n=200) |
| resnet18_subject_level_binary_s1 | CDR 0 | 266 | -0.68 | +0.73 | -0.40 (n=119) |
| resnet18_subject_level_binary_s1 | CDR >= 0.5 | 81 | -0.54 | +0.06 | -0.13 (n=81) |
| resnet18_subject_level_binary_s1 | age >= 60 | 166 | -0.55 | +0.26 | -0.38 (n=166) |
| resnet18_subject_level_binary_s1 | CDR 0, age >= 60 | 85 | -0.48 | +0.44 | -0.43 (n=85) |
| resnet18_subject_level_binary_s1 | partial r(score, label | age, nWBV) | 347 | +0.16 (partial) | | |
| resnet18_subject_level_binary_s2 | all | 347 | -0.80 | +0.73 | -0.43 (n=200) |
| resnet18_subject_level_binary_s2 | CDR 0 | 266 | -0.70 | +0.63 | -0.17 (n=119) |
| resnet18_subject_level_binary_s2 | CDR >= 0.5 | 81 | -0.47 | +0.27 | -0.18 (n=81) |
| resnet18_subject_level_binary_s2 | age >= 60 | 166 | -0.52 | +0.27 | -0.34 (n=166) |
| resnet18_subject_level_binary_s2 | CDR 0, age >= 60 | 85 | -0.46 | +0.30 | -0.10 (n=85) |
| resnet18_subject_level_binary_s2 | partial r(score, label | age, nWBV) | 347 | +0.14 (partial) | | |
| resnet18_subject_level_age60_binary_s0 | all | 166 | -0.44 | +0.11 | -0.19 (n=166) |
| resnet18_subject_level_age60_binary_s0 | CDR 0 | 85 | -0.37 | +0.08 | -0.04 (n=85) |
| resnet18_subject_level_age60_binary_s0 | CDR >= 0.5 | 81 | -0.45 | +0.13 | -0.09 (n=81) |
| resnet18_subject_level_age60_binary_s0 | age >= 60 | 166 | -0.44 | +0.11 | -0.19 (n=166) |
| resnet18_subject_level_age60_binary_s0 | CDR 0, age >= 60 | 85 | -0.37 | +0.08 | -0.04 (n=85) |
| resnet18_subject_level_age60_binary_s0 | partial r(score, label | age, nWBV) | 166 | +0.00 (partial) | | |