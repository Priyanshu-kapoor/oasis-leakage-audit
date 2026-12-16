# Performance vs slice position (fullmodel_on_age60_seeds)

Runs: resnet18_subject_level_binary_s0, resnet18_subject_level_binary_s1, resnet18_subject_level_binary_s2. Evaluation restricted to age >= 60.0.
Mean across runs (sd across runs). CI = mean over runs of the per-run 95% subject-bootstrap CI.

| slice bin | subjects | subject bal. acc | subject AUROC [CI] | slice AUROC |
|---|---|---|---|---|
| 100-109 | 166 | 0.556 (0.023) | 0.596 (0.020) [0.512, 0.683] | 0.586 (0.017) |
| 110-119 | 166 | 0.595 (0.026) | 0.636 (0.021) [0.551, 0.717] | 0.622 (0.017) |
| 120-129 | 166 | 0.663 (0.023) | 0.683 (0.031) [0.599, 0.762] | 0.667 (0.029) |
| 130-139 | 166 | 0.614 (0.013) | 0.657 (0.027) [0.570, 0.739] | 0.646 (0.024) |
| 140-149 | 166 | 0.619 (0.013) | 0.640 (0.006) [0.553, 0.726] | 0.633 (0.007) |
| 150-160 | 166 | 0.605 (0.020) | 0.641 (0.010) [0.556, 0.721] | 0.626 (0.007) |
| all | 166 | 0.638 (0.015) | 0.670 (0.016) [0.589, 0.748] | 0.630 (0.016) |