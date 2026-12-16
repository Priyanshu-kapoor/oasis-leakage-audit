# Performance vs slice position (subject_level_seeds)

Runs: resnet18_subject_level_binary_s0, resnet18_subject_level_binary_s1, resnet18_subject_level_binary_s2.
Mean across runs (sd across runs). CI = mean over runs of the per-run 95% subject-bootstrap CI.

| slice bin | subjects | subject bal. acc | subject AUROC [CI] | slice AUROC |
|---|---|---|---|---|
| 100-109 | 347 | 0.707 (0.035) | 0.808 (0.001) [0.760, 0.853] | 0.799 (0.004) |
| 110-119 | 347 | 0.734 (0.030) | 0.845 (0.012) [0.802, 0.888] | 0.832 (0.010) |
| 120-129 | 347 | 0.797 (0.015) | 0.862 (0.012) [0.817, 0.902] | 0.853 (0.013) |
| 130-139 | 347 | 0.758 (0.012) | 0.848 (0.007) [0.804, 0.890] | 0.838 (0.007) |
| 140-149 | 347 | 0.767 (0.008) | 0.836 (0.008) [0.784, 0.882] | 0.830 (0.011) |
| 150-160 | 347 | 0.756 (0.017) | 0.838 (0.009) [0.789, 0.881] | 0.827 (0.008) |
| all | 347 | 0.777 (0.010) | 0.872 (0.006) [0.833, 0.907] | 0.830 (0.006) |