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

## 2026-12-16 - Task 2, first look: performance vs slice position (seed 0)

**Question.** Which axial levels carry the signal? One model trained on all slices, evaluated per 10-slice bin;
each subject is scored only from its slices in that bin (mean probability). Subject splits only.
Script `scripts/slice_position.py`; outputs `results/slice_position/{subject_level_s0, age60_s0}.{md,csv,png}`.
CIs: 300 subject-bootstrap resamples (first look; final version uses 500 and three seeds).

**Anatomical levels (by eye, one subject, OAS1_0028 mpr-1, not verified against an atlas).** Slice index increases
from inferior to superior: 100 = orbits, temporal lobes and posterior fossa; 110-120 = midbrain and medial temporal
lobe; 130 = basal ganglia and third ventricle; 140-150 = bodies of the lateral ventricles; 160 = top of the
lateral ventricles. Mean images over subjects are sharp, so the slices appear spatially normalised across subjects
(consistent with the OASIS atlas-registered images, not verified).

| slice bin | subject AUROC, all subjects [95% CI] | subject AUROC, age >= 60 model and subjects [95% CI] |
|---|---|---|
| 100-109 | 0.809 [0.762, 0.856] | 0.546 [0.464, 0.628] |
| 110-119 | 0.851 [0.816, 0.889] | 0.558 [0.479, 0.646] |
| 120-129 | 0.865 [0.823, 0.906] | 0.616 [0.532, 0.692] |
| 130-139 | 0.851 [0.813, 0.895] | 0.619 [0.525, 0.708] |
| 140-149 | 0.845 [0.803, 0.891] | 0.598 [0.509, 0.689] |
| 150-160 | 0.840 [0.796, 0.887] | 0.606 [0.531, 0.692] |
| all slices | 0.875 [0.845, 0.909] | 0.617 [0.531, 0.703] |

**Reading (provisional, one seed).** The curve is nearly flat: every bin from 110 upward is within the CIs of every
other. The lowest bin (100-109, skull base and orbits) is weakest in both cohorts. In the age-matched cohort the
upper bins (120-160, basal ganglia and ventricles) look better than the lower ones (100-119), which would fit
ventricular enlargement as the usable signal, but the CIs overlap heavily, so this is a hypothesis for the
three-seed analysis, not a finding. No bin beats using all slices.

## 2026-12-16 - Task 1 with three seeds (0, 1, 2)

**Setup.** As on 2026-12-15, repeated with seeds 1 and 2 (the seed changes both the fold assignment and the training
randomness). Per seed: `results/inflation_resnet18_binary_s{0,1,2}.md`; combined by `scripts/seed_summary.py` into
`results/inflation_resnet18_binary_seeds.md`. Entries: mean +/- sd across seeds [envelope of the per-seed 95%
subject-bootstrap CIs].

| split | slice bal. acc | subject bal. acc | subject AUROC | inflation, subject bal. acc | inflation, subject AUROC |
|---|---|---|---|---|---|
| random image | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | +0.223 +/- 0.010 [+0.165, +0.289] | +0.128 +/- 0.006 [+0.088, +0.176] |
| scan level | 0.984 +/- 0.009 | 0.994 +/- 0.006 | 1.000 +/- 0.000 | +0.217 +/- 0.008 [+0.155, +0.275] | +0.128 +/- 0.006 [+0.088, +0.177] |
| subject level | 0.745 +/- 0.007 [0.697, 0.788] | 0.777 +/- 0.010 [0.709, 0.835] | 0.872 +/- 0.006 [0.821, 0.912] | 0 | 0 |
| subject level, age >= 60 | 0.580 +/- 0.012 [0.524, 0.641] | 0.622 +/- 0.030 [0.524, 0.730] | 0.643 +/- 0.026 [0.534, 0.759] | -0.016 +/- 0.045 [-0.133, +0.113] | -0.027 +/- 0.031 [-0.138, +0.086] |

Age checks per seed (`results/age_confound_checks{,_s1,_s2}.json`), subject balanced accuracy:

| check | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| age-only logistic regression, all subjects | 0.820 | 0.820 | 0.820 |
| full-cohort ResNet scored on its subjects aged >= 60 | 0.652 | 0.622 | 0.641 |
| age-only logistic regression, age >= 60 cohort | 0.472 | 0.487 | 0.525 |

**Reading.** All seed-0 conclusions hold, and the seed-to-seed sd is small next to the effects: inflation of
+0.22 subject balanced accuracy (sd 0.01) from random or scan-level splits; honest subject-split 0.78 (sd 0.01);
age alone 0.82; image signal beyond age about 0.62-0.65 at age >= 60 (sd 0.03). The age >= 60-trained model is no
better than the full-cohort model on the same subjects (-0.016 +/- 0.045). Confidence: high for the inflation,
medium for the size of the age-independent signal (166 subjects, wide CIs).

## 2026-12-16 - Task 2: slice position across three seeds

**Setup.** `scripts/slice_position.py` (500 subject-bootstrap resamples per run and bin), three analyses:
full-cohort models on all subjects; age >= 60-trained models; full-cohort models scored only on subjects aged >= 60.
Outputs `results/slice_position/{subject_level_seeds, age60_seeds, fullmodel_on_age60_seeds}.{md,csv,png}`.
Subject AUROC per bin, mean (sd) across seeds [mean of per-seed 95% CIs]:

| slice bin (approx. level) | full cohort | age >= 60 models | full-cohort models on age >= 60 |
|---|---|---|---|
| 100-109 (orbits, posterior fossa) | 0.808 (0.001) [0.760, 0.853] | 0.592 (0.041) [0.507, 0.676] | 0.596 (0.020) [0.512, 0.683] |
| 110-119 (midbrain, medial temporal) | 0.845 (0.012) [0.802, 0.888] | 0.586 (0.026) [0.497, 0.670] | 0.636 (0.021) [0.551, 0.717] |
| 120-129 (basal ganglia, 3rd ventricle) | 0.862 (0.012) [0.817, 0.902] | 0.646 (0.029) [0.564, 0.729] | 0.683 (0.031) [0.599, 0.762] |
| 130-139 | 0.848 (0.007) [0.804, 0.890] | 0.631 (0.011) [0.545, 0.717] | 0.657 (0.027) [0.570, 0.739] |
| 140-149 (lateral ventricles) | 0.836 (0.008) [0.784, 0.882] | 0.619 (0.024) [0.534, 0.704] | 0.640 (0.006) [0.553, 0.726] |
| 150-160 (upper ventricles) | 0.838 (0.009) [0.789, 0.881] | 0.631 (0.024) [0.545, 0.714] | 0.641 (0.010) [0.556, 0.721] |
| all slices | 0.872 (0.006) [0.833, 0.907] | 0.643 (0.026) [0.555, 0.726] | 0.670 (0.016) [0.589, 0.748] |

Paired contrast, bin 120-129 minus bin 100-109 (subject AUROC, same subjects, 2,000 resamples,
`scripts/bin_contrast.py`):

| analysis | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| full cohort | +0.056 [+0.017, +0.095] | +0.043 [+0.001, +0.084] | +0.065 [+0.023, +0.113] |
| full-cohort models on age >= 60 | +0.077 [-0.003, +0.154] | +0.083 [+0.004, +0.163] | +0.100 [+0.027, +0.174] |
| age >= 60 models | +0.069 [-0.013, +0.152] | +0.047 [-0.034, +0.132] | +0.047 [-0.029, +0.125] |

**Reading.** In all three analyses and all seeds the 120-129 bin (basal ganglia and third-ventricle level) is the
best and 100-109 (skull base, orbits, posterior fossa) the worst; the paired difference is +0.04 to +0.10 AUROC and
its CI excludes 0 in 5 of 9 cases. Using all slices beats any single bin. Caveat that limits this: the two bins were
chosen AFTER seeing the seed-0 curve, so the contrast is exploratory and the CIs are optimistic (selection effect);
seeds 1-2 reuse the same subjects, so they are not an independent replication. Fits the idea that ventricular /
periventricular atrophy is the most usable 2D signal, but the per-bin curve is shallow and the anatomy labels are by
eye. Confidence: low to medium.

## 2026-12-16 - Task 2: attribution maps on held-out subjects

**Setup.** Re-ran the seed-0 subject-level and age >= 60 configurations with fold weights saved
(`configs/attr_*.yaml`); both reproduced the original runs exactly (subject bal. acc 0.778 and 0.597, AUROC 0.875
and 0.617), so the maps belong to the models reported above. For each fold model, only that fold's test subjects;
mpr-1 of MR1, every 3rd slice (7,266 slices / 346 subjects; 3,486 / 166 at age >= 60). Methods, target = CDR >= 0.5
logit: Grad-CAM on the last ResNet block (4 x 4 cells at 128 px, so very coarse); integrated gradients (IG), black
baseline, 32 steps, absolute values. Maps averaged per slice bin and class. A rough head mask (threshold 12/255,
largest component, holes filled) splits each slice into background, a 6 px rim (about 1 cm: scalp and skull) and
inner head. Script `scripts/attribution.py`; outputs `results/attribution/{subject_level_s0, age60_s0}{_maps.png, .md,
_regions.csv}`.

Share of total attribution (full-cohort model; age >= 60 model in brackets), averaged over bins:

| region | area share | Grad-CAM | IG |
|---|---|---|---|
| background | 0.68 | 0.54-0.58 (0.61-0.65) | 0.01 (0.02) |
| rim (scalp, skull) | 0.09 | 0.10-0.11 (0.09-0.10) | 0.22-0.25 (0.26-0.28) |
| inner head | 0.23 | 0.31-0.36 (0.26-0.29) | 0.74-0.76 (0.71-0.72) |

Within the head, the rim holds about 28% of the area and gets about 24% (Grad-CAM) or 24-28% (IG) of the
attribution, so there is no overall preference for the skull rim. Shares barely change across slice bins.

**What the maps show (qualitative).** Mean images are sharp, so averaging maps across subjects is reasonable.
IG, both classes and both models: strong attribution along the posterior (occipital) skull arc in every bin, and in
the 130-160 bins a pattern outlining the lateral ventricles and the periventricular tissue. Grad-CAM is coarse and
weights the posterior half of the head; in the full-cohort model it also leaks into the background at the image
corner. IG shows a faint regular grid, a known stride artefact of ResNet gradients.

**Caveats.** IG with a black baseline gives (near) zero to black pixels by construction, so its tiny background share
says nothing about whether the model ignores the background; IG also scales with pixel intensity, which favours the
bright scalp. Grad-CAM at 4 x 4 cannot localise anything as small as the hippocampus. These maps are descriptive, not
evidence of what the model "uses"; the Task 3 masking experiments are the right test of the posterior-rim pattern.

## 2026-12-17/18 - Task 3: shortcuts, confounds and masking

**Region masks.** `scripts/masks.py` labels every 128 px slice as background, outer 6 px rim of the head (scalp and
skull, approximately) and inner head (mostly brain; at low slices also orbits and face). Threshold 12/255, largest
component, holes filled, erosion for the rim. Visually checked on random slices; it is a geometric approximation, not
a skull-strip.

**Shortcut probes** (`scripts/shortcuts.py`, outputs `results/shortcuts/`). Per-slice logistic regression and
gradient boosting on one feature set at a time, same subject folds as the CNN, subject = mean probability, 3 seeds.
Subject AUROC, mean over seeds [envelope of per-seed 95% CIs], best of the two models:

| feature set | all subjects | age >= 60 |
|---|---|---|
| 4 px image border (mostly background) | 0.656 [0.555, 0.745] (boosting) | 0.598 [0.491, 0.708] |
| head geometry (area, centroid, box) | 0.633 [0.555, 0.713] (logistic) | 0.546 [0.439, 0.661] |
| mean intensity (1 number) | 0.761 [0.699, 0.819] (boosting) | 0.556 [0.457, 0.649] |
| 32-bin intensity histogram + mean, sd | 0.880 [0.832, 0.921] | 0.690 [0.593, 0.782] |
| ResNet-18 on the full image (for comparison) | 0.872 [0.821, 0.912] | 0.643 [0.534, 0.759] |

**Table-variable classifiers** (`scripts/tabular_checks.py`, `results/tabular_checks.md`), subject level, same folds:

| features | all subjects AUROC | age >= 60 AUROC |
|---|---|---|
| age | 0.844 [0.802, 0.884] | 0.457 [0.342, 0.587] |
| nWBV (normalised whole-brain volume, from the OASIS table) | 0.904 [0.873, 0.935] | 0.705 [0.620, 0.787] |
| age + nWBV | 0.895 [0.861, 0.927] | 0.746 [0.662, 0.822] |

**Masking** (`input_mask` in the config; `configs/mask_*.yaml`, `results/mask_*`). ResNet-18 trained and tested on
one region only, subject split:

| input | subject bal. acc | subject AUROC |
|---|---|---|
| full image (reference, 3 seeds) | 0.777 +/- 0.010 | 0.872 +/- 0.006 |
| inner head only (3 seeds) | 0.785 +/- 0.003 | 0.877 +/- 0.011 |
| rim only, scalp and skull (3 seeds) | 0.621 +/- 0.020 | 0.720 +/- 0.009 |
| age >= 60: full image (3 seeds) | 0.622 +/- 0.030 | 0.643 +/- 0.026 |
| age >= 60: inner head only (seed 0) | 0.635 [0.564, 0.711] | 0.675 [0.594, 0.757] |
| age >= 60: rim only (seed 0) | 0.506 [0.428, 0.582] | 0.488 [0.398, 0.580] |

**Reading.**
1. No strong non-anatomical shortcut. Borders and head position/size carry a
   little information on the full cohort (AUROC 0.63-0.66), most of which disappears at age >= 60 (0.55-0.60, CIs
   including 0.5): they track age (head size and position, scalp) more than dementia.
2. Removing the scalp and skull changes nothing (inner-only 0.877 vs full 0.872), and the scalp/skull ring alone is
   at chance in the age-matched cohort (0.488). The posterior-skull pattern in the IG maps is therefore not a disease
   shortcut; on the full cohort the rim's 0.72 AUROC is age information.
3. The strongest finding: a 32-bin intensity histogram, which knows nothing about where anything is, matches the CNN
   (0.880 vs 0.872) and beats it at age >= 60 (0.690 vs 0.643). The histogram measures the share of dark CSF versus
   tissue, i.e. global atrophy; the OASIS table's single atrophy number nWBV does as well or better (0.904; 0.705 at
   age >= 60). So the CNN's performance is consistent with it having learned global atrophy, which mixes ageing and
   dementia, not a localised disease pattern. This is a consistency argument, not proof of what the CNN uses.
Confidence: high for the masking result and the absence of a border/position shortcut; medium for the
"global atrophy" interpretation (indirect, 166 subjects in the age-matched cohort).

## 2026-12-18 - Does the CNN add anything beyond age and brain volume?

`scripts/incremental_value.py` (outputs `results/incremental_value/`). Per subject, the CNN's out-of-fold score
(logit of the mean slice probability) is stacked with age and nWBV in a logistic regression, cross-validated on the
CNN run's own subject folds, and compared with age + nWBV alone. Gain = AUROC difference; 95% CI by paired subject
bootstrap; p from 1,000 permutations of the CNN score across subjects (keeps age and nWBV intact).

| models / cohort | AUROC age+nWBV | AUROC CNN alone | AUROC age+nWBV+CNN | gain (3 seeds) |
|---|---|---|---|---|
| full-cohort CNN, all 347 subjects | 0.894-0.895 | 0.865-0.875 | 0.894-0.900 | -0.001 to +0.005, all CIs include 0 |
| full-cohort CNN, scored on 166 subjects >= 60 | 0.736-0.742 | 0.660-0.689 | 0.734-0.745 | -0.002 to +0.005, all CIs include 0 |
| CNN trained on >= 60 only | 0.742-0.748 | 0.617-0.670 | 0.732-0.747 | -0.009 to -0.001, all CIs include 0 |

Permutation p: 0.03-0.79; the one p < 0.05 (seed 2, full cohort, gain +0.005) is a single seed among nine with a
bootstrap CI including 0, and I read it as noise.

**Reading.** On these slices the CNN's subject score carries no measurable information about dementia beyond age
and one global atrophy number from the OASIS table. Combined with the histogram probe and the masking results, the
CNN is best described as a global-atrophy estimator. Caveats: the stacking has a small leak (a training subject's
CNN score came from a CNN whose training set included the outer test fold; the second stage fits only 3-4 weights);
nWBV is itself image-derived from the original 3D scans, so this says the 2D CNN does not beat a classical volumetric
measure, not that images are useless. Confidence: high that the gain is below ~0.02 AUROC on the full cohort; the
age >= 60 CIs allow up to ~+0.04.

## 2026-12-18 - Masking at age >= 60 completed to 3 seeds

| input (age >= 60, subject split) | subject bal. acc | subject AUROC |
|---|---|---|
| full image (3 seeds) | 0.622 +/- 0.030 | 0.643 +/- 0.026 |
| inner head only (3 seeds) | 0.623 +/- 0.019 | 0.673 +/- 0.012 |
| scalp/skull rim only (3 seeds) | 0.508 +/- 0.021 | 0.497 +/- 0.009 |

The single-seed result holds: the rim alone is at chance once age is matched; the brain region alone is at least as
good as the full image.

## 2026-12-19 - Attention-MIL over the slices of a scan

`src/mil.py`, configs `configs/mil_*.yaml`, summary `scripts/mil_summary.py` -> `results/mil_summary.md`,
`results/mil_attention_by_slice.png`. One model per scan: ResNet-18 slice encoder, gated attention pooling over the
61 slices (Ilse et al., 2018), linear classifier; one random scan per subject per epoch; 20 epochs with inner
subject-grouped validation for epoch selection; subject score = mean over that subject's scans. Same folds as the
ResNet-18 runs.

| model | cohort | subject bal. acc | subject AUROC |
|---|---|---|---|
| ResNet-18 + mean slice probability | all subjects | 0.777 +/- 0.010 | 0.872 +/- 0.006 |
| attention-MIL | all subjects | 0.782 +/- 0.033 | 0.856 +/- 0.011 |
| ResNet-18 + mean slice probability | age >= 60 | 0.622 +/- 0.030 | 0.643 +/- 0.026 |
| attention-MIL | age >= 60 | 0.625 +/- 0.027 | 0.646 +/- 0.047 |

Learned attention, relative to uniform (1.0), all subjects: skull-base band 100-109 0.74-0.77, bands 120-149
1.01-1.13; similar for both classes. At age >= 60 the profile is flatter (0.85-1.10) and slightly favours lower bands.

**Reading.** Learning which slices to use does not help: MIL ties with plain slice averaging in both cohorts. The
attention is close to uniform, which fits the Task 2 finding of a flat slice-position curve and the global-atrophy
interpretation: the signal is spread over the brain rather than concentrated at one level. The down-weighting of the
skull base agrees with that band being the weakest in Task 2. Negative result, high confidence for the full cohort;
the age >= 60 attention profile is noisy (seed sd up to 0.1).

## 2026-12-19 - Second backbone: EfficientNet-B0

`arch: efficientnet_b0` in `src/train.py` (1-channel stem from summed ImageNet weights), configs
`configs/effb0_subject_level_binary_s*.yaml`; everything else identical to the ResNet-18 subject-level runs.

| backbone (subject split, 3 seeds) | slice bal. acc | subject bal. acc | subject AUROC | gain over age + nWBV |
|---|---|---|---|---|
| ResNet-18 | 0.745 | 0.777 +/- 0.010 | 0.872 +/- 0.006 | -0.001 to +0.005 |
| EfficientNet-B0 | 0.735 | 0.767 +/- 0.030 | 0.865 +/- 0.013 [0.808, 0.911] | -0.001 to +0.002 |

**Reading.** A different architecture lands in the same place, and also adds nothing over age + nWBV
(`results/incremental_value/effb0_full_cohort.md`). The honest-split number and the "global atrophy" conclusion are
not ResNet-specific. Not run for EfficientNet: the random/scan splits (the leakage mechanism is shown model-free by
k-NN) and the age >= 60 cohort (time).

## 2026-12-19 - What the CNN's "dementia score" tracks

`scripts/score_correlates.py` -> `results/score_correlates.md`. Spearman rho between the out-of-fold subject score
(logit of mean slice probability) and table variables; ResNet-18, subject split, 3 seeds (range shown).

| group | n | rho with nWBV | rho with age | rho with MMSE |
|---|---|---|---|---|
| all subjects | 347 | -0.79 to -0.83 | +0.73 to +0.79 | -0.39 to -0.48 (n=200 with MMSE) |
| CDR 0 only (healthy) | 266 | -0.68 to -0.74 | +0.63 to +0.74 | -0.17 to -0.40 (n=119) |
| CDR >= 0.5 only | 81 | -0.31 to -0.54 | +0.06 to +0.27 | -0.13 to -0.19 |
| CDR 0 and age >= 60 | 85 | -0.46 to -0.61 | +0.30 to +0.46 | -0.10 to -0.43 |
| age >= 60 model, its own cohort | 166 | -0.44 | +0.11 | -0.19 |

Partial rank correlation of score with label after removing age and nWBV: +0.13 to +0.16 (full cohort), +0.00
(age >= 60 model).

**Reading.** Among healthy subjects alone, where there is no disease to detect, the "dementia" score is strongly
correlated with brain volume (rho about -0.7) and age (+0.7): the score rises with atrophy whether or not the person is
demented. The model trained only on subjects >= 60 still correlates with nWBV (-0.44) but hardly with age (+0.11), so
age-matching removes the age shortcut but leaves the atrophy signal. A small residual association with the label
beyond age and nWBV remains in the full-cohort models (partial rho about 0.15) but does not translate into a
measurable AUROC gain (incremental-value test). MMSE is missing for most young subjects, so MMSE correlations are on
n = 200 and partly reflect the label. Single-number correlations; descriptive.

## 2026-12-19 - Shuffled-label control, Kaggle-style 4-class, nWBV regression (seed 0)

**Shuffled-label control** (`shuffle_subject_labels: true`; each subject gets another subject's label, so the labels
mean nothing but each subject still has one consistent label):

| split | slice bal. acc | subject bal. acc | subject AUROC |
|---|---|---|---|
| random image, shuffled labels | 1.000 | 1.000 [1.000, 1.000] | 1.000 |
| subject level, shuffled labels | 0.513 | 0.505 [0.461, 0.549] | 0.515 |

On the random split the network scores perfectly on labels that carry no information about dementia. The random-split
1.000 therefore cannot be evidence of disease detection: it is what the model reaches by recognising the person. The
subject split correctly returns chance. This is the cleanest single demonstration of the leakage.

**Kaggle-style 4-class task** (the form usually reported for this dataset):

| split | slice accuracy | slice bal. acc | subject bal. acc | subject macro AUROC |
|---|---|---|---|---|
| random image | 0.999 | 1.000 | 1.000 | 1.000 |
| subject level | 0.691 | 0.400 | 0.442 [0.381, 0.634] | 0.736 |

Subject confusion matrix (rows true ND / VeryMild / Mild / Moderate): [218 33 15 0] [18 33 7 0] [6 7 8 0] [0 1 1 0].
Plain accuracy (0.691) looks respectable only because 77% of subjects are Non Demented; balanced accuracy is 0.44 and
neither Moderate subject is recognised. Moderate has 2 subjects: no per-class claim is possible.

**CNN regression of nWBV** (`scripts/regress_target.py`; ResNet-18, MSE on the subject's nWBV, fixed 6 epochs, no
epoch selection, subject folds): predicted vs true nWBV per subject Pearson r = 0.94 (MAE 0.016; r = 0.82 within
age >= 60). Used as a dementia score (lower volume = more likely demented), the predicted nWBV reaches AUROC 0.892
(true nWBV 0.906), above the dementia classifier itself (0.872); at age >= 60, 0.668 (true 0.713; classifier 0.643).

**Reading.** The 2D slices encode global brain volume very accurately, and a network trained only to measure volume
classifies dementia as well as one trained on the dementia labels. Together with the incremental-value and correlation
results: what the classifier learns is, as far as these tests can tell, brain volume. Seed 0 only at this point;
more seeds queued.

## 2026-12-19 - Test-retest reliability of the CNN score

`scripts/reliability.py` -> `results/reliability.md`, from existing out-of-fold predictions (no training). Scan
score = logit of the mean slice probability of one acquisition.

| run | ICC(1,1) over scans | median diff, repeat scans same session | median diff, MR1 vs MR2 (19 subj.) | median diff, two random subjects | AUROC from one random scan | AUROC from all scans |
|---|---|---|---|---|---|---|
| ResNet-18 s0 / s1 / s2 | 0.979 / 0.981 / 0.985 | 0.18-0.20 | 0.69-0.85 | 3.9-4.2 | 0.864-0.874 | 0.865-0.875 |
| ResNet-18, age >= 60 model s0 | 0.959 | 0.22 | - | 2.20 | 0.616 | 0.617 |
| EfficientNet-B0 s0 | 0.975 | 0.23 | 1.02 | 3.39 | 0.849 | 0.850 |
| attention-MIL s0 | 0.987 | 0.16 | 0.47 | 3.14 | 0.856 | 0.856 |

**Reading.** The score is a highly stable property of the person (ICC about 0.98): repeat acquisitions in one session
differ by about 5% of the between-person spread, and a second session days to weeks later by about 20%. Averaging the
3-4 repeats gains nothing over one scan (AUROC difference <= 0.002). This is the same fact that drives the leakage
from the model's side: a subject's scans are near-interchangeable, so seeing one in training is seeing them all. It
also means the subject-level CIs are not limited by scan noise; they are limited by the number of subjects.

## 2026-12-19 - Extra seeds for the shuffled-label, 4-class and nWBV-regression results

| experiment | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| shuffled labels, random split: subject bal. acc | 1.000 | 1.000 | (not run) |
| shuffled labels, subject split: subject bal. acc / AUROC | 0.505 / 0.515 | 0.521 / 0.587 | 0.542 / 0.569 |
| 4-class, random split: slice accuracy | 0.999 | 0.999 | (not run) |
| 4-class, subject split: slice accuracy / subject bal. acc | 0.691 / 0.442 | 0.708 / 0.469 | 0.719 / 0.389 |
| nWBV regression: r with true nWBV | 0.943 | 0.944 | 0.943 |
| nWBV regression as dementia score: AUROC all / age >= 60 | 0.892 / 0.668 | 0.891 / 0.669 | 0.889 / 0.660 |

The shuffled-label subject split stays near chance across seeds (AUROC 0.52-0.59; the upper value shows how far chance
wanders with 347 subjects). Added: nWBV regression trained only on subjects >= 60 (seed 0): r = 0.81 with true nWBV,
and as a dementia score AUROC 0.703 (true nWBV 0.713) - higher than the dementia classifier trained on the same
subjects (0.643 +/- 0.026). In the age-matched cohort, a network told to measure brain volume separates dementia
better than a network told to detect dementia: with 166 subjects the direct label is a noisier training signal than
the continuous volume target. Single seed for this last comparison.

## 2026-12-19 - Leakage dose-response (seed 0; more seeds queued)

`leak_slices_per_test_subject: k` in `src/train.py`: k random images of every test subject are moved into training,
the rest of that subject is scored. Subject split otherwise unchanged (configs `configs/leak{k}_*`).

| leaked images per test subject (of ~244) | slice bal. acc | subject bal. acc [95% CI] | subject AUROC |
|---|---|---|---|
| 0 (subject split) | 0.745 | 0.777 [0.709, 0.835] (3 seeds) | 0.872 |
| 1 | 0.767 | 0.803 [0.750, 0.855] | 0.912 |
| 3 | 0.791 | 0.836 [0.789, 0.880] | 0.910 |
| 10 | 0.871 | 0.912 [0.882, 0.941] | 0.960 |
| 61 (about one scan's worth) | 0.894 | 0.930 [0.901, 0.958] | 0.975 |
| all other scans (scan-level split) | 0.984 | 0.994 | 1.000 |

**Reading.** Leakage acts like a dose: a single leaked slice per person already lifts AUROC by +0.04, ten slices
by +0.09. The curve has not reached the scan-level split even at 61 random slices, because 61 random slices drawn
from 3-4 scans cover each slice position only partly; the scan-level split leaks every position from near-identical
repeat scans. So it is not just "the same person" but "the same person at the same position" that gives the last step
to 1.0 - consistent with the nearest-neighbour distances (same slice of a repeat scan is the closest image).

## 2026-12-19 - Brain age from healthy brains

`scripts/regress_target.py --target age --healthy-only` (ResNet-18 regresses age, trained on CDR 0 subjects of the
training folds only, 8 epochs) and `scripts/brainage_summary.py` -> `results/brainage_summary.md`. The gap
(predicted - true age) is bias-corrected with a line fitted on healthy subjects of the other folds (standard
correction for regression to the mean; without it every old person looks "younger" and the raw gap AUROC is 0.37).

| seed | MAE healthy | r healthy | corrected gap >= 60: CDR 0 / CDR >= 0.5 | difference [95% CI] | AUROC gap | AUROC age | age+gap | age+nWBV | age+nWBV+gap |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 6.7 y | 0.934 | +0.6 / +2.3 | +1.8 [-0.5, +4.2] | 0.564 | 0.465 | 0.532 | 0.737 | 0.732 |
| 1 | 7.1 y | 0.924 | +0.4 / +2.9 | +2.5 [+0.2, +4.9] | 0.577 | 0.398 | 0.535 | 0.736 | 0.731 |
| 2 | 6.5 y | 0.937 | +0.5 / +2.0 | +1.5 [-0.7, +3.8] | 0.551 | 0.464 | 0.532 | 0.742 | 0.739 |

**Reading.** The slices predict age well (r 0.93, MAE about 7 years across 18-96). Among subjects >= 60, demented
brains look about 2 years older than healthy brains of the same age, but the CI includes 0 in 2 of 3 seeds, the gap
alone barely separates the classes (AUROC 0.55-0.58), and it adds nothing to age + nWBV. A model of healthy ageing
explains little of dementia here, whereas brain volume does: what separates the groups at >= 60 is atrophy beyond
age, not "looking older" to a network trained on healthy ageing. Negative result; honest caveat: only 266 healthy
training subjects, half of them under 30, so the model knows old healthy brains less well.

## 2026-12-19 - Learning curve (how many subjects does the CNN need?)

`train_subject_frac` in `src/train.py`: a class-stratified fraction of the training subjects of each fold is kept,
the test folds are unchanged (configs `configs/lc{25,50}_*`). About 278 training subjects per fold at 100%.

| training subjects | subject bal. acc | subject AUROC |
|---|---|---|
| 25% (~70) | 0.744 +/- 0.048 | 0.819 +/- 0.030 |
| 50% (~139) | 0.740 +/- 0.034 | 0.828 +/- 0.041 |
| 100% (~278) | 0.777 +/- 0.010 | 0.872 +/- 0.006 |

(3 seeds each.) **Reading.** Performance still rises from 50% to 100% (+0.04 AUROC) and the seed spread shrinks, so
the CNN is data-limited; 70 subjects already give 0.82. With 4x more subjects the CNN might reach the 0.90 that one
volume number gives, but nothing here suggests it would go beyond it. Caveat: three points, overlapping error bars
at 25-50%.

Dose-response with 3 seeds where available: 1 leaked image 0.902 +/- 0.013 AUROC, 10 leaked images 0.953 +/- 0.021
(subject split 0.872 +/- 0.006).

## 2026-12-19 (night) - Leakage dose-response, all 3 seeds; summary figure

`scripts/summary_figure.py` -> `results/leakage_dose.md`, `results/summary_figure.png`.

| leaked images per test subject | subject bal. acc | subject AUROC |
|---|---|---|
| 0 (subject split) | 0.777 +/- 0.010 | 0.872 +/- 0.006 |
| 1 | 0.802 +/- 0.021 | 0.902 +/- 0.013 |
| 3 | 0.851 +/- 0.019 | 0.917 +/- 0.015 |
| 10 | 0.899 +/- 0.040 | 0.953 +/- 0.021 |
| 61 | 0.927 +/- 0.003 | 0.979 +/- 0.004 |
| scan-level split | 0.994 | 1.000 |
| random-image split | 1.000 | 1.000 |

The seed-0 picture holds: monotone rise, one leaked image per person already +0.03 AUROC, and 61 random images still
short of the scan-level split. All experiments are finished; from here only the write-up and the project document.
