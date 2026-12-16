# Performance vs slice position (age60_s0)

Runs: resnet18_subject_level_age60_binary_s0.
Mean across runs (sd across runs). CI = mean over runs of the per-run 95% subject-bootstrap CI.

| slice bin | subjects | subject bal. acc | subject AUROC [CI] | slice AUROC |
|---|---|---|---|---|
| 100-109 | 166 | 0.526 | 0.546 [0.464, 0.628] | 0.551 |
| 110-119 | 166 | 0.537 | 0.558 [0.479, 0.646] | 0.565 |
| 120-129 | 166 | 0.573 | 0.616 [0.532, 0.692] | 0.603 |
| 130-139 | 166 | 0.614 | 0.619 [0.525, 0.708] | 0.614 |
| 140-149 | 166 | 0.603 | 0.598 [0.509, 0.689] | 0.594 |
| 150-160 | 166 | 0.585 | 0.606 [0.531, 0.692] | 0.590 |
| all | 166 | 0.597 | 0.617 [0.531, 0.703] | 0.587 |