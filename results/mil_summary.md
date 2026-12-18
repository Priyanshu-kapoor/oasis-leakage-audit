# Attention-MIL (src/mil.py) vs ResNet-18 slice averaging, subject-level splits

Mean +/- sd over 3 seeds; per-seed 95% subject-bootstrap CI envelope in brackets.

| model | cohort | subject bal. acc | subject AUROC |
|---|---|---|---|
| ResNet-18 + mean prob | subject_level | 0.777 +/- 0.010 | 0.872 +/- 0.006 [0.821, 0.912] |
| attention-MIL | subject_level | 0.782 +/- 0.033 | 0.856 +/- 0.011 [0.803, 0.908] |

Relative attention by 10-slice band (subject_level; 1.0 = uniform weight; columns = label 0 / 1):

| band | CDR 0 | CDR >= 0.5 |
|---|---|---|
| 100-109 | 0.74 | 0.77 |
| 110-119 | 0.94 | 0.94 |
| 120-129 | 1.07 | 1.01 |
| 130-139 | 1.13 | 1.09 |
| 140-149 | 1.10 | 1.10 |
| 150-159 | 1.03 | 1.08 |
| 160-169 | 0.97 | 1.08 |

| model | cohort | subject bal. acc | subject AUROC |
|---|---|---|---|
| ResNet-18 + mean prob | subject_level_age60 | 0.622 +/- 0.030 | 0.643 +/- 0.026 [0.531, 0.753] |
| attention-MIL | subject_level_age60 | 0.625 +/- 0.027 | 0.646 +/- 0.047 [0.507, 0.755] |

Relative attention by 10-slice band (subject_level_age60; 1.0 = uniform weight; columns = label 0 / 1):

| band | CDR 0 | CDR >= 0.5 |
|---|---|---|
| 100-109 | 1.05 | 0.98 |
| 110-119 | 1.10 | 1.09 |
| 120-129 | 1.05 | 1.08 |
| 130-139 | 1.03 | 1.03 |
| 140-149 | 0.92 | 0.94 |
| 150-159 | 0.85 | 0.90 |
| 160-169 | 0.86 | 0.88 |
