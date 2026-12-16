# Leakage gradient (reference: `resnet18_subject_level_binary_s2`)

Point estimate [95% bootstrap CI over subjects, 1000 resamples]. Subject level = mean slice probability.
Inflation = run minus reference on the SAME subjects (paired resampling).

| run | subjects | slice bal. acc | subject bal. acc | slice AUROC | subject AUROC | inflation bal. acc (slice) | inflation bal. acc (subject) | inflation AUROC (subject) |
|---|---|---|---|---|---|---|---|---|
| resnet18_random_image_binary_s2 | 347 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.247 [+0.211, +0.289] | +0.214 [+0.165, +0.267] | +0.125 [+0.090, +0.166] |
| resnet18_scan_level_binary_s2 | 347 | 0.989 [0.978, 0.997] | 0.994 [0.979, 1.000] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | +0.237 [+0.200, +0.275] | +0.208 [+0.155, +0.262] | +0.125 [+0.088, +0.163] |
| resnet18_subject_level_binary_s2 | 347 | 0.753 [0.717, 0.788] | 0.786 [0.737, 0.835] | 0.829 [0.792, 0.865] | 0.875 [0.838, 0.909] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| resnet18_subject_level_age60_binary_s2 | 166 | 0.576 [0.527, 0.623] | 0.613 [0.540, 0.682] | 0.610 [0.545, 0.669] | 0.641 [0.556, 0.719] | -0.030 [-0.084, +0.022] | -0.028 [-0.116, +0.067] | -0.047 [-0.138, +0.043] |

Runs on a subset of subjects (e.g. age >= 60) are compared with the reference on their shared subjects only.