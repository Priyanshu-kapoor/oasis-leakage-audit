# Shortcut probes (subject-level splits)

Subject AUROC: mean over seeds (sd) [envelope of per-seed 95% subject-bootstrap CIs]; subject bal. acc mean.

| split | features | model | seeds | subject AUROC | subject bal. acc |
|---|---|---|---|---|---|
| subject_level | border | hgb | 3 | 0.656 (0.032) [0.555, 0.745] | 0.516 |
| subject_level | border | logreg | 3 | 0.575 (0.030) [0.468, 0.669] | 0.538 |
| subject_level | geometry | hgb | 3 | 0.558 (0.010) [0.478, 0.640] | 0.533 |
| subject_level | geometry | logreg | 3 | 0.633 (0.006) [0.555, 0.713] | 0.570 |
| subject_level | histogram | hgb | 3 | 0.880 (0.002) [0.837, 0.920] | 0.783 |
| subject_level | histogram | logreg | 3 | 0.880 (0.008) [0.832, 0.921] | 0.793 |
| subject_level | mean | hgb | 3 | 0.761 (0.005) [0.699, 0.819] | 0.701 |
| subject_level | mean | logreg | 3 | 0.688 (0.003) [0.625, 0.748] | 0.642 |
| subject_level | slice | hgb | 3 | 0.498 (0.004) [0.423, 0.571] | 0.500 |
| subject_level | slice | logreg | 3 | 0.500 (0.000) [0.500, 0.500] | 0.500 |
| subject_level_age60 | border | hgb | 3 | 0.598 (0.021) [0.491, 0.708] | 0.557 |
| subject_level_age60 | border | logreg | 3 | 0.561 (0.022) [0.449, 0.669] | 0.535 |
| subject_level_age60 | geometry | hgb | 3 | 0.505 (0.055) [0.384, 0.658] | 0.496 |
| subject_level_age60 | geometry | logreg | 3 | 0.546 (0.024) [0.439, 0.661] | 0.529 |
| subject_level_age60 | histogram | hgb | 3 | 0.681 (0.010) [0.585, 0.775] | 0.658 |
| subject_level_age60 | histogram | logreg | 3 | 0.690 (0.014) [0.593, 0.782] | 0.663 |
| subject_level_age60 | mean | hgb | 3 | 0.549 (0.004) [0.455, 0.642] | 0.535 |
| subject_level_age60 | mean | logreg | 3 | 0.556 (0.006) [0.457, 0.649] | 0.515 |
| subject_level_age60 | slice | hgb | 3 | 0.503 (0.006) [0.417, 0.594] | 0.499 |
| subject_level_age60 | slice | logreg | 3 | 0.500 (0.000) [0.500, 0.500] | 0.500 |