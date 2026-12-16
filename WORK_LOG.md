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

## 2026-12-12 - Raw-pixel memorisation probes (Task 1)

**Question.** Can a model with no notion of anatomy score well just by finding near-copies of the test image in the
training set? If yes on a split, that split measures lookup, not diagnosis.

**Setup.** Binary task (CDR 0 vs >= 0.5). Images from the 128 px cache, area-downsampled to 64 x 64, as raw pixel
vectors. 5-fold CV, seed 0, same folds as the CNN runs. k-NN: Euclidean, k = 5, probability = vote share.
Logistic regression: standardise, PCA to 256 components (fitted on the training folds only), class-balanced weights.
Subject level = mean slice probability. 95% CIs: 1,000 bootstrap resamples over subjects.
Script `scripts/baselines.py`; outputs `results/baselines/<method>_<split>_binary_px64_seed0/`.

| method | split | subjects | slice bal. acc | subject bal. acc | subject AUROC | test images whose nearest train image is the same subject |
|---|---|---|---|---|---|---|
| k-NN | random image | 347 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100% |
| k-NN | scan level | 347 | 0.990 [0.974, 1.000] | 0.994 [0.979, 1.000] | 1.000 [1.000, 1.000] | 98.8% |
| k-NN | subject level | 347 | 0.575 [0.550, 0.602] | 0.558 [0.516, 0.601] | 0.756 [0.702, 0.809] | 0% |
| k-NN | subject level, age >= 60 | 166 | 0.538 [0.493, 0.581] | 0.582 [0.508, 0.655] | 0.580 [0.490, 0.666] | 0% |
| log. reg. | random image | 347 | 0.815 [0.794, 0.837] | 0.911 [0.879, 0.942] | 0.962 [0.944, 0.979] | - |
| log. reg. | scan level | 347 | 0.786 [0.762, 0.811] | 0.887 [0.851, 0.925] | 0.945 [0.923, 0.967] | - |
| log. reg. | subject level | 347 | 0.663 [0.628, 0.698] | 0.705 [0.649, 0.763] | 0.803 [0.748, 0.856] | - |
| log. reg. | subject level, age >= 60 | 166 | 0.565 [0.522, 0.605] | 0.608 [0.536, 0.681] | 0.641 [0.557, 0.723] | - |

Majority-class baseline: balanced accuracy 0.500 everywhere.
Median nearest-neighbour distance (64 px vectors in [0,1]): 0.87 for random and scan-level splits, 4.11 (subject) and
4.44 (age >= 60).

**Reading.**
- A pixel-lookup classifier is perfect on the random split and still 0.99 on the scan-level split, then drops to
  0.56-0.58 when subjects are held out. Separating repeat scans is not enough: the other mpr acquisitions of the same
  person are near-copies, so only the subject split removes the leak.
- On the subject split the pixel baselines are above chance in AUROC (0.76-0.80), and lose most of it when restricted
  to age >= 60 (0.58-0.64). Part of what raw pixels separate in the full cohort is likely age-related anatomy; this is a
  hypothesis to test with the CNN and the age-matched split, not a conclusion.
- Not yet explained: why the nearest-neighbour distance is the same for random and scan-level splits.

Single seed; fold assignment variance not yet measured.

## 2026-12-15 - Why the scan-level split leaks as much as the random split

**Question.** The k-NN nearest-neighbour distance was the same (median 0.87) on random and scan-level splits, although
the scan-level split removes every other slice of the test image's own scan. What is the nearest neighbour then?

**Setup.** 40 random subjects (seed 0) with at least two MR1 scans; slices 110, 130, 150 (120 pairs). Euclidean
distance between 64 x 64 pixel vectors in [0, 1] (same features as the k-NN probe).

| pair | median distance | IQR |
|---|---|---|
| same slice index, other mpr repeat of the same session | 1.06 | 0.71-1.57 |
| adjacent slice, same scan | 1.30 | 1.15-1.53 |
| other subject, same slice index | 6.79 | 6.22-7.38 |

Exactly identical repeat pairs: 0 / 120.

**Reading.** The same slice from a repeat acquisition is at least as close as the adjacent slice of the same scan, and
about six times closer than another person. The repeats are not byte copies, but for a pixel-level matcher they are
near-duplicates, so holding out a scan leaves its twin in training. This is why the scan-level split gives almost no
protection (k-NN 0.994 subject balanced accuracy) and only a subject split removes the leak.
Sample of 120 pairs; distances on the 64 px features only.

## 2026-12-15 - ResNet-18 on the four splits (3 of 4 finished)

**Setup.** ResNet-18, ImageNet weights with the RGB stem summed to one channel, 128 px, binary CDR 0 vs >= 0.5,
5-fold CV, seed 0, 8 epochs, AdamW lr 3e-4 with one-cycle schedule, batch 128, class-weighted cross-entropy,
left-right flip and shift augmentation, AMP. Epoch chosen per fold on an inner validation split grouped like the outer
split. Configs `configs/resnet18_<split>_binary_s0.yaml`; outputs `results/resnet18_<split>_binary_s0/`.
95% CIs: 1,000 bootstrap resamples over subjects.

| split | subjects | slice bal. acc | subject bal. acc (mean prob) | subject AUROC | fold sd (subject bal. acc) |
|---|---|---|---|---|---|
| random image | 347 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 |
| scan level | 347 | 0.990 [0.984, 0.995] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.005 |
| subject level, age >= 60 | 166 | 0.571 [0.521, 0.618] | 0.597 [0.521, 0.668] | 0.617 [0.531, 0.701] | 0.041 |
| subject level | 347 | (stopped in fold 1; pending) | | | |

Majority vote gives the same picture (age >= 60: subject bal. acc 0.609 [0.537, 0.677]).
Epochs picked on inner validation: random 8,7,8,6,8; scan 8,8,8,5,8; age >= 60: 6,1,1,5,3.

**Reading so far.** The CNN reproduces the pixel k-NN pattern: perfect on random and scan-level splits, and modest
(0.60 subject balanced accuracy) once subjects are held out and the cohort is age-matched. The CNN at age >= 60 is
no better than raw-pixel logistic regression on the same split (0.608 [0.536, 0.681]); the overlap of the CIs means
no claim that the CNN adds anything there. The full-cohort subject-level run is needed to separate the subject leak
from the age effect.

## 2026-12-16 - Task 1 leakage gradient complete (ResNet-18, seed 0) and the age confound

**Subject-level run finished.** Same setup as 2026-12-15. Epochs picked on inner validation: 3, 1, 4, 5, 2.
Slice bal. acc 0.745 [0.709, 0.782]; subject bal. acc (mean prob) 0.778 [0.721, 0.835]; subject AUROC
0.875 [0.842, 0.912]; majority vote 0.772 [0.714, 0.829]; fold sd of subject bal. acc 0.036.
Subject confusion matrix (rows true CDR 0 / >= 0.5): [[230, 36], [25, 56]].

**Leakage gradient** (`scripts/inflation.py`, `results/inflation_resnet18_binary_s0.md`). Inflation = run minus the
subject-level run on the same subjects, paired bootstrap over subjects (1,000 resamples).

| split | subjects | slice bal. acc | subject bal. acc | subject AUROC | inflation, slice bal. acc | inflation, subject bal. acc | inflation, subject AUROC |
|---|---|---|---|---|---|---|---|
| random image | 347 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.255 [+0.221, +0.291] | +0.222 [+0.169, +0.278] | +0.125 [+0.088, +0.158] |
| scan level | 347 | 0.990 [0.984, 0.995] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.245 [+0.209, +0.281] | +0.222 [+0.167, +0.273] | +0.125 [+0.092, +0.163] |
| subject level (reference) | 347 | 0.745 [0.709, 0.782] | 0.778 [0.721, 0.833] | 0.875 [0.837, 0.912] | 0 | 0 | 0 |
| subject level, age >= 60 | 166 | 0.571 [0.524, 0.618] | 0.597 [0.524, 0.664] | 0.617 [0.534, 0.700] | -0.030 [-0.081, +0.021] | -0.054 [-0.133, +0.019] | -0.043 [-0.127, +0.041] |

(The age >= 60 row's inflation compares, on the same 166 subjects, the model trained on age >= 60 subjects with the
full-cohort model.)

**Age confound checks** (`results/age_confound_checks.json`, same subject folds, seed 0).

| model | evaluated on | subject bal. acc | subject AUROC |
|---|---|---|---|
| logistic regression on AGE ONLY | all 347 subjects | 0.820 [0.777, 0.860] | 0.845 [0.804, 0.884] |
| ResNet-18 trained on all subjects | all 347 subjects | 0.778 [0.721, 0.833] | 0.875 [0.837, 0.912] |
| ResNet-18 trained on all subjects | its 166 subjects aged >= 60 | 0.652 [0.570, 0.723] | 0.660 [0.569, 0.738] |
| ResNet-18 trained on age >= 60 only | 166 subjects aged >= 60 | 0.597 [0.524, 0.664] | 0.617 [0.534, 0.700] |
| logistic regression on AGE ONLY | 166 subjects aged >= 60 | 0.472 [0.398, 0.546] | 0.441 [0.356, 0.531] |

**Reading.**
1. Random-image and scan-level splits inflate subject balanced accuracy by +0.22 [+0.17, +0.28] over the honest
   subject split, and give a perfect 1.000. The scan-level split removes almost none of the inflation, because the
   repeat acquisitions of a session are near-duplicates (WORK_LOG 2026-12-15). Confidence: high (same pattern in a
   model-free pixel k-NN, tight paired CIs).
2. Slice-level scoring is slightly lower than subject-level here (0.745 vs 0.778 on the subject split), so aggregation
   did not inflate the honest number; the inflation comes from the split. Single seed.
3. Most of the honest 0.78 can be explained by age: a one-feature age classifier reaches 0.82 balanced accuracy. When the
   classes are age-matched (>= 60), the CNN falls to about 0.60-0.65 and age alone is at chance. So the evidence for
   an image-based dementia signal beyond age is modest: CIs at age >= 60 exclude 0.5 but only by a few points.
   Confidence: medium (one seed, 166 subjects, about 33 per test fold).
4. Training on age >= 60 only did not help those subjects (-0.054 [-0.133, +0.019] vs the full-cohort model):
   fewer training subjects may cost more than removing the young controls gains. Not significant.

**Caveats.** One seed per configuration; 8-epoch budget with early epochs picked in several folds (fast overfitting
on held-out subjects); hyperparameters not tuned; age taken from the MR1 row of a Kaggle mirror of the OASIS table.
