# Leakage gradient (reference: `resnet18_subject_level_binary_s0`)

Point estimate [95% bootstrap CI over subjects, 1000 resamples]. Subject level = mean slice probability.
Inflation = run minus reference on the SAME subjects (paired resampling).

| run | subjects | slice bal. acc | subject bal. acc | slice AUROC | subject AUROC | inflation bal. acc (slice) | inflation bal. acc (subject) | inflation AUROC (subject) |
|---|---|---|---|---|---|---|---|---|
| resnet18_random_image_binary_s0 | 347 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.255 [+0.221, +0.291] | +0.222 [+0.169, +0.278] | +0.125 [+0.088, +0.158] |
| resnet18_scan_level_binary_s0 | 347 | 0.990 [0.984, 0.995] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] | 1.000 [1.000, 1.000] | +0.245 [+0.209, +0.281] | +0.222 [+0.167, +0.273] | +0.125 [+0.092, +0.163] |
| resnet18_subject_level_binary_s0 | 347 | 0.745 [0.709, 0.782] | 0.778 [0.721, 0.833] | 0.836 [0.800, 0.872] | 0.875 [0.837, 0.912] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| resnet18_subject_level_age60_binary_s0 | 166 | 0.571 [0.524, 0.618] | 0.597 [0.524, 0.664] | 0.587 [0.525, 0.650] | 0.617 [0.534, 0.700] | -0.030 [-0.081, +0.021] | -0.054 [-0.133, +0.019] | -0.043 [-0.127, +0.041] |

Runs on a subset of subjects (e.g. age >= 60) are compared with the reference on their shared subjects only.