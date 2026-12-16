# Performance vs slice position (age60_seeds)

Runs: resnet18_subject_level_age60_binary_s0, resnet18_subject_level_age60_binary_s1, resnet18_subject_level_age60_binary_s2.
Mean across runs (sd across runs). CI = mean over runs of the per-run 95% subject-bootstrap CI.

| slice bin | subjects | subject bal. acc | subject AUROC [CI] | slice AUROC |
|---|---|---|---|---|
| 100-109 | 166 | 0.555 (0.026) | 0.592 (0.041) [0.507, 0.676] | 0.587 (0.033) |
| 110-119 | 166 | 0.560 (0.021) | 0.586 (0.026) [0.497, 0.670] | 0.584 (0.025) |
| 120-129 | 166 | 0.618 (0.039) | 0.646 (0.029) [0.564, 0.729] | 0.633 (0.029) |
| 130-139 | 166 | 0.592 (0.021) | 0.631 (0.011) [0.545, 0.717] | 0.622 (0.008) |
| 140-149 | 166 | 0.594 (0.008) | 0.619 (0.024) [0.534, 0.704] | 0.612 (0.023) |
| 150-160 | 166 | 0.596 (0.010) | 0.631 (0.024) [0.545, 0.714] | 0.619 (0.029) |
| all | 166 | 0.622 (0.030) | 0.643 (0.026) [0.555, 0.726] | 0.610 (0.023) |