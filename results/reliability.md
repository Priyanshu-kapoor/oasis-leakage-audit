# Test-retest reliability of the CNN score (scan score = logit of mean slice probability)

| run | ICC(1,1) over scans | median abs diff: repeat scans, same session | MR1 vs MR2 (n subj) | two random subjects | AUROC one random scan (mean of 200 draws) | AUROC all scans |
|---|---|---|---|---|---|---|
| resnet18_subject_level_binary_s0 | 0.979 | 0.20 | 0.82 (19) | 4.19 | 0.873 (sd 0.002) | 0.874 |
| resnet18_subject_level_binary_s1 | 0.981 | 0.18 | 0.69 (19) | 3.87 | 0.864 (sd 0.002) | 0.865 |
| resnet18_subject_level_binary_s2 | 0.985 | 0.19 | 0.85 (19) | 3.97 | 0.874 (sd 0.002) | 0.875 |
| resnet18_subject_level_age60_binary_s0 | 0.959 | 0.22 | - (0) | 2.20 | 0.616 (sd 0.005) | 0.617 |
| effb0_subject_level_binary_s0 | 0.975 | 0.23 | 1.02 (19) | 3.39 | 0.849 (sd 0.002) | 0.850 |
| mil_subject_level_binary_s0 | 0.987 | 0.16 | 0.47 (19) | 3.14 | 0.856 (sd 0.003) | 0.856 |