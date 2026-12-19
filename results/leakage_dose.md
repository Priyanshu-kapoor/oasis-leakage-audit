# Leakage dose-response (subject split; k random images of each test subject moved into training)

| leaked images per test subject | subject bal. acc | subject AUROC |
|---|---|---|
| 0 | 0.777 +/- 0.010 | 0.872 +/- 0.006 |
| 1 | 0.802 +/- 0.021 | 0.902 +/- 0.013 |
| 3 | 0.851 +/- 0.019 | 0.917 +/- 0.015 |
| 10 | 0.899 +/- 0.040 | 0.953 +/- 0.021 |
| 61 | 0.927 +/- 0.003 | 0.979 +/- 0.004 |
| all other scans (scan-level split) | 0.994 | 1.000 |
| everything (random-image split) | 1.000 | 1.000 |

Mean +/- sd over seeds 0-2.