# Work log (research record)

## 2026-12-12 - Dataset audit and pipeline set-up

**What and why.** Before any modelling, measured every fact the design depends on (subjects per class, repeat scans,
sessions, slice range, image size), because the leakage audit is only as good as the grouping variable.

**Data.** Kaggle "OASIS Alzheimer's Detection" (ninadaithal/imagesoasis), 86,437 JPEGs, plus the OASIS-1
cross-sectional demographics table (`oasis_cross-sectional.csv`, Kaggle mirror jboysen/mri-and-alzheimers).
Full table: `results/data_audit.md` (script `scripts/audit_data.py`).

| class | images | subjects | scans | median age (range) | subjects aged >= 60 |
|---|---|---|---|---|---|
| Non Demented | 67,222 | 266 | 1,102 | 43.5 (18-94) | 85 |
| Very mild Dementia | 13,725 | 58 | 225 | 77 (62-90) | 58 |
| Mild Dementia | 5,002 | 21 | 82 | 78 (65-96) | 21 |
| Moderate Dementia | 488 | 2 | 8 | 82 (78-86) | 2 |
| total | 86,437 | 347 | 1,417 | | 166 |

- Filenames `OAS1_xxxx_MRk_mpr-N_<slice>.jpg` parsed for all images; no subject has more than one label.
- Every scan contributes exactly 61 slices, indices 100-160, contiguous. Scans per subject: 4 for 280 subjects,
  3 for 45, 8 for 19 (two sessions x 4), 2 for 2, 6 for 1. 19 subjects have a second session (MR2), all Non Demented.
- Images: 496 x 248, stored as RGB with three identical channels; axial slices with the head lying sideways
  (anterior-posterior along the width, left-right along the height); skull and scalp are present (not skull-stripped).
  The 2:1 frame suggests the in-plane geometry was resampled; not verified against the original volumes.
- Demographics matched 347/347 subjects; the folder class agrees with the table's CDR for all 200 subjects with a
  CDR value. 147 Non Demented subjects have no CDR (the young controls).
- Single-example look at near-duplication (OAS1_0028, slice 130): mean absolute pixel difference 7.3 to the
  adjacent slice of the same scan, 10.7-11.4 to the same slice of the repeat scans, 23.1 to another subject.
  Anecdotal; the k-NN analysis over all images is the real test.

**Decisions.**
- Main task binary, CDR 0 vs CDR >= 0.5: Moderate has 2 subjects, so no 4-class per-class claim is possible;
  3-class (0 / 0.5 / >= 1, Mild+Moderate merged) kept as a secondary task.
- Age is a severe confound (Non Demented median 43.5 vs 77-78 for demented); the age >= 60 subset is nearly balanced
  (85 vs 81 subjects) and becomes a fourth split type.
- Splits (5-fold, stratified by the task label): random image; scan level (group = one mpr acquisition); subject level;
  subject level restricted to age >= 60.
- Images padded to square with zeros, then area-resized to 128 and 224 px (keeps aspect ratio; costs half the pixels).
- Epoch chosen on an inner validation split grouped the same way as the outer split; the test fold is never used.
- Subject aggregation: mean slice probability (primary), majority vote and top-20% mean as sensitivity checks.
- Uncertainty: 95% percentile bootstrap over subjects (1,000 resamples) plus fold mean +/- sd.

**Pipeline check (smoke test, plumbing only).** 20 subjects x 10 slices, 1 epoch, 2 folds, binary, 128 px.
Numbers are near chance as expected for 100 training images and are not results.

| run | slice bal. acc [95% CI] | subject bal. acc (mean prob) [95% CI] |
|---|---|---|
| random_image | 0.514 [0.425, 0.577] | 0.512 [0.342, 0.714] |
| subject_level | 0.537 [0.445, 0.642] | 0.488 [0.297, 0.727] |

Full-data timing (subject split, fold 0, 55,205 training images, 128 px, ResNet-18, AMP): about 23 s per epoch, so a
5-fold x 8-epoch run is about 17 min at 128 px.
