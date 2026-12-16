# Leakage gradient (reference: `resnet18_subject_level_binary_s1`)

Point estimate [95% bootstrap CI over subjects, 1000 resamples]. Subject level = mean slice probability.
Inflation = run minus reference on the SAME subjects (paired resampling).

| run | subjects | slice bal. acc | subject bal. acc | slice AUROC | subject AUROC | inflation bal. acc (slice) | inflation bal. acc (subject) | inflation AUROC (subject) |
|---|---|---|---|---|---|---|---|---|
| resnet18_random_image_binary_s1 | 347 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.261 [+0.223, +0.299] | +0.233 [+0.180, +0.289] | +0.135 [+0.095, +0.176] |
| resnet18_scan_level_binary_s1 | 347 | 0.973 [0.958, 0.986] | 0.988 [0.968, 1.000] | 0.992 [0.982, 0.998] | 1.000 [0.999, 1.000] | +0.235 [+0.202, +0.270] | +0.221 [+0.168, +0.275] | +0.135 [+0.096, +0.177] |
| resnet18_subject_level_binary_s1 | 347 | 0.739 [0.697, 0.775] | 0.767 [0.709, 0.817] | 0.824 [0.783, 0.862] | 0.865 [0.821, 0.905] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| resnet18_subject_level_age60_binary_s1 | 166 | 0.593 [0.546, 0.641] | 0.656 [0.584, 0.730] | 0.634 [0.570, 0.701] | 0.670 [0.583, 0.759] | -0.002 [-0.049, +0.042] | +0.034 [-0.048, +0.113] | +0.009 [-0.078, +0.086] |

Runs on a subset of subjects (e.g. age >= 60) are compared with the reference on their shared subjects only.