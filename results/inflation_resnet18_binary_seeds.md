# Leakage gradient, ResNet-18, binary, seeds [0, 1, 2]

mean +/- sd across seeds [envelope of the per-seed 95% subject-bootstrap CIs]. Inflation = run minus the subject-level run of the same seed on the same subjects (paired).

| split | slice bal. acc | subject bal. acc | subject AUROC | inflation slice bal. acc | inflation subject bal. acc | inflation subject AUROC |
|---|---|---|---|---|---|---|
| random_image | 1.000 +/- 0.000 [1.000, 1.000] | 1.000 +/- 0.000 [1.000, 1.000] | 1.000 +/- 0.000 [1.000, 1.000] | +0.254 +/- 0.007 [+0.211, +0.299] | +0.223 +/- 0.010 [+0.165, +0.289] | +0.128 +/- 0.006 [+0.088, +0.176] |
| scan_level | 0.984 +/- 0.009 [0.958, 0.997] | 0.994 +/- 0.006 [0.968, 1.000] | 1.000 +/- 0.000 [0.999, 1.000] | +0.239 +/- 0.006 [+0.200, +0.281] | +0.217 +/- 0.008 [+0.155, +0.275] | +0.128 +/- 0.006 [+0.088, +0.177] |
| subject_level | 0.745 +/- 0.007 [0.697, 0.788] | 0.777 +/- 0.010 [0.709, 0.835] | 0.872 +/- 0.006 [0.821, 0.912] | +0.000 +/- 0.000 [+0.000, +0.000] | +0.000 +/- 0.000 [+0.000, +0.000] | +0.000 +/- 0.000 [+0.000, +0.000] |
| subject_level_age60 | 0.580 +/- 0.012 [0.524, 0.641] | 0.622 +/- 0.030 [0.524, 0.730] | 0.643 +/- 0.026 [0.534, 0.759] | -0.020 +/- 0.016 [-0.084, +0.042] | -0.016 +/- 0.045 [-0.133, +0.113] | -0.027 +/- 0.031 [-0.138, +0.086] |

The age >= 60 row's inflation compares, on the same 166 subjects, the age >= 60-trained model with the full-cohort model.