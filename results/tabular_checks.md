# Table-variable classifiers (subject folds as the CNN)

Subject AUROC / balanced accuracy: mean over seeds [envelope of per-seed 95% subject-bootstrap CIs].

| cohort | features | subject AUROC | subject bal. acc |
|---|---|---|---|
| subject_level | age | 0.844 [0.802, 0.884] | 0.827 |
| subject_level | nWBV | 0.904 [0.873, 0.935] | 0.833 |
| subject_level | age + nWBV | 0.895 [0.861, 0.927] | 0.826 |
| subject_level_age60 | age | 0.457 [0.342, 0.587] | 0.495 |
| subject_level_age60 | nWBV | 0.705 [0.620, 0.787] | 0.652 |
| subject_level_age60 | age + nWBV | 0.746 [0.662, 0.822] | 0.696 |