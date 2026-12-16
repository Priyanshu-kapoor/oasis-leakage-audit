# Performance vs slice position (subject_level_s0)

Runs: resnet18_subject_level_binary_s0.
Mean across runs (sd across runs). CI = mean over runs of the per-run 95% subject-bootstrap CI.

| slice bin | subjects | subject bal. acc | subject AUROC [CI] | slice AUROC |
|---|---|---|---|---|
| 100-109 | 347 | 0.726 | 0.809 [0.762, 0.856] | 0.801 |
| 110-119 | 347 | 0.751 | 0.851 [0.816, 0.889] | 0.840 |
| 120-129 | 347 | 0.785 | 0.865 [0.823, 0.906] | 0.858 |
| 130-139 | 347 | 0.757 | 0.851 [0.813, 0.895] | 0.843 |
| 140-149 | 347 | 0.773 | 0.845 [0.803, 0.891] | 0.842 |
| 150-160 | 347 | 0.751 | 0.840 [0.796, 0.887] | 0.832 |
| all | 347 | 0.778 | 0.875 [0.845, 0.909] | 0.836 |