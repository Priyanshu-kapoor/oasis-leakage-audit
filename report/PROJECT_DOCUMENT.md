# OASIS leakage and confound audit: complete project document

Everything about the project in one place: the question and answer, the data, every method in plain words, every
experiment (including the ones that failed or were dropped), a guide to the repository, likely interview questions,
and, as appendices, the dated research log, the lab notebook and the AI-use log.

Repository: https://github.com/Priyanshu-kapoor/oasis-leakage-audit · local copy `Documents\oasis-audit` ·
short write-up: `report/writeup.md`. Work done 12-20 December 2026 on a Windows laptop (RTX 4060 Laptop, 8 GB).

---

## 1. The project in one page

**Assignment.** Kaggle "OASIS Alzheimer's Detection" (ninadaithal/imagesoasis): 2D MRI slices from OASIS-1 in four
classes. (1) Core: a leakage and evaluation audit: random-image vs subject-level splits, slice-level vs subject-level
metrics, and how much the score is inflated. (2) If time: does accuracy depend on slice position, and which anatomical
levels carry the signal? (3) Optional: can shortcuts (borders, intensity, head position) predict the class, and does
masking the brain change the result?

**Answer in five sentences.**
1. Splitting images at random gives a perfect 1.000; holding out whole people gives 0.777 balanced accuracy (AUROC 0.872):
   the random split inflates the score by +0.22 [95% CI +0.17, +0.29].
2. The cause is near-duplicate leakage: each person has 3-4 almost identical repeat scans, so even holding out scans
   (not people) still scores 0.994, and the random split scores 1.000 even on meaningless shuffled labels.
3. The honest score is mostly age: demented subjects are ~35 years older on median, age alone scores 0.82, and among
   people aged 60+ the CNN reaches only ~0.62.
4. What the CNN learns is global brain shrinkage (atrophy): a brightness histogram and a single brain-volume number
   (nWBV) match it, a network trained only to measure volume classifies as well, and the CNN adds nothing to age + nWBV.
5. Slice position matters little (flat curve, basal-ganglia band slightly best, skull base worst), and there is no
   border, head-position or skull shortcut.

**Headline numbers (subject level, 3 seeds, ResNet-18 unless stated).**

| result | value |
|---|---|
| random-image split, subject balanced accuracy | 1.000 |
| scan-level split | 0.994 ± 0.006 |
| subject-level split | 0.777 ± 0.010 (AUROC 0.872 ± 0.006) |
| inflation, random vs subject split | +0.223 ± 0.010 [+0.165, +0.289] |
| subject-level, age >= 60 cohort | 0.622 ± 0.030 (AUROC 0.643 ± 0.026) |
| age alone (all subjects) | 0.820 [0.777, 0.860] |
| nWBV alone, AUROC (all / age >= 60) | 0.904 / 0.705 |
| CNN added to age + nWBV, AUROC gain | -0.009 to +0.005 (all CIs include 0) |
| shuffled labels: random split / subject split | 1.000 / 0.51-0.54 |

---

## 2. The data (all measured by script, `scripts/audit_data.py` -> `results/data_audit.md`)

* 86,437 JPEG slices, 496 x 248 px, RGB with three identical channels (used as grayscale).
* File name `OAS1_<subject>_MR<session>_mpr-<repeat>_<slice>.jpg`; parsed by `src/data/parse.py`, which fails loudly
  on any other name (none failed).
* 347 subjects, 1,417 scans (a scan = one `mpr` acquisition of one session). Every scan has exactly 61 slices,
  indices 100-160, running from the skull base (100) to the upper ventricles/cortex (160).
* Most subjects have 3 or 4 repeat acquisitions (`mpr-1` ... `mpr-4`) from the same session. 19 subjects have a second
  session (MR2), all non-demented.
* Subjects per class: Non Demented 266, Very mild 58, Mild 21, Moderate 2. Images per class follow the same proportions.
* The slices are lying sideways: anterior is to the right, the left-right axis runs along the image height (checked by
  viewing images; matters for the flip augmentation, see AI-log entry 1).
* Demographics: `oasis_cross-sectional.csv` (Kaggle mirror jboysen/mri-and-alzheimers) matched 347/347 subjects; its
  CDR agrees with the folder class for all 200 subjects that have a CDR (young controls have none).
* **The age confound:** median age 43.5 for Non Demented vs 77-82 for the demented classes; every demented subject is
  >= 60. At age >= 60 there are 85 non-demented and 81 demented subjects.

---

## 3. Design decisions (each with its reason and the rejected alternative)

| decision | why | rejected alternative |
|---|---|---|
| Main task binary, CDR 0 vs CDR >= 0.5 | Moderate has 2 subjects, so per-class 4-class results are meaningless | 4-class as main task (run only as the "Kaggle-style" comparison) |
| Subject is the unit of independence | slices and repeat scans of one person are near-copies | treating 86k slices as independent samples |
| `StratifiedGroupKFold`, 5 folds, grouped by subject | keeps each person in one fold and the class balance per fold | plain `KFold` (unstratified folds with few demented subjects) |
| Scan-level split grouped by subject + session + mpr | isolates the effect of repeat scans: the leakage gradient random > scan > subject | none; it is the intermediate step the brief asks for |
| Age >= 60 cohort | removes the age gap (85 vs 81, age alone at chance) | regressing age out of the images (harder to explain, needs more assumptions) |
| Epoch chosen on an inner validation split grouped like the outer split | no test-fold peeking; a leaky outer split also gets a leaky inner split, so only one thing changes | picking the epoch on the test fold, or a fixed epoch for all |
| Subject score = mean slice probability; majority vote and top-20% as checks | simple, uses all slices; checks show the conclusion does not depend on the rule | majority vote as primary (throws away confidence) |
| 95% CIs by bootstrap over subjects | subjects are the independent units | bootstrap over slices (far too narrow) |
| Balanced accuracy, macro-F1, AUROC, confusion matrix, majority baseline | 78/22 class imbalance makes plain accuracy misleading | accuracy alone |
| 3 seeds per main experiment | a single split is anecdotal | one seed |
| ResNet-18, ImageNet weights, 1-channel stem, 128 px, 8 epochs, AMP | fits 8 GB VRAM, ~17 min per 5-fold run | larger models / 224 px (slower, and the question is about evaluation) |
| Pad to square then resize | keeps the aspect ratio | stretching to square |
| Augmentation: left-right flip + shifts up to 6% | mild and anatomically valid; keeps the comparison about the split | heavy augmentation (would change two things at once) |
| Class-weighted cross-entropy | 78/22 imbalance | oversampling |
| Raw-pixel k-NN and logistic regression probes | cannot learn anatomy: a high score means lookup of near-copies | only CNN results (mechanism less clear) |

---

## 4. Methods in plain words (for the interview)

* **Subject-level bootstrap CI.** Resample the subjects (not slices) with replacement 1,000 times, recompute the metric
  each time, take the 2.5th and 97.5th percentiles.
* **Paired bootstrap for inflation.** In each resample, compute the metric for both splits on the same subjects and
  take the difference; shared sampling noise cancels.
* **Raw-pixel k-NN probe.** Classify a test image by the labels of its 5 most similar training images in plain pixel
  space (64 x 64). It has no notion of anatomy.
* **Nearest-neighbour same-subject rate.** For each test image, is its closest training image the same person?
* **Shuffled-label control.** Give every subject another subject's label (a permutation over subjects); labels now
  carry no disease information but each person still has one consistent label. Whatever a split scores here is
  achievable by recognising people.
* **Leakage dose-response.** Move k random slices of every test person into training and score the rest.
* **Per-bin slice evaluation.** Score each subject from one 10-slice band at a time using the same trained model.
* **Paired bin contrast.** AUROC(band A) - AUROC(band B) on the same resampled subjects.
* **Grad-CAM.** Weights the last convolutional feature maps by their gradient; only as sharp as the 4 x 4 grid at 128 px.
* **Integrated gradients.** Adds up gradients along a straight path from a black image to the real one; per-pixel,
  but depends on the baseline.
* **Attention-MIL.** One model per scan: a ResNet-18 encodes each of the 61 slices, a small attention network gives each
  slice a weight (summing to 1), and the weighted average is classified. The weights show which slices the model uses.
* **Shortcut probe.** A simple classifier sees only one crude property of the slice (border pixels, brightness
  histogram, head position and size).
* **Region masking.** Retrain the CNN with everything outside one region set to black (brain only, or scalp/skull ring
  only). Regions come from a threshold + largest-component + erosion mask (`scripts/masks.py`), not a skull-strip.
* **nWBV.** Normalised whole-brain volume from the OASIS table: the brain's share of the intracranial volume. It
  falls with age and with dementia, so it is a one-number summary of atrophy.
* **Incremental-value test.** Logistic regression on age + nWBV vs age + nWBV + CNN score, cross-validated on the same
  subject folds. Gain = AUROC difference; CI by paired bootstrap; p by permuting the CNN score across subjects.
* **Brain age.** A CNN regresses age, trained on healthy subjects only; brain-age gap = predicted - true age. The raw gap
  is biased (predictions shrink to the mean), so it is corrected with a line fitted on healthy subjects of other folds.
* **ICC(1,1).** The share of score variance that lies between people rather than between repeat scans of one person.
* **Learning curve.** Train on 25 / 50 / 100% of the training subjects; test folds unchanged.

---

## 5. Register of every experiment

Status: **kept** = in the write-up; **repo only** = in the repository and this document, not in the short write-up;
**negative** = a null or negative result, reported; **failed/fixed** = something went wrong (see section 6).

| # | question | how (script / configs) | seeds | result | status |
|---|---|---|---|---|---|
| 1 | Dataset facts | `scripts/audit_data.py` | - | 347 subjects, 1,417 scans, 61 slices, classes 266/58/21/2 | kept |
| 2 | Does a pixel lookup score high on leaky splits? | `scripts/baselines.py` (k-NN, logistic regression, 64 px) | 0 | k-NN 1.000 / 0.994 / 0.558 / 0.582 (random / scan / subject / age >= 60); same-subject NN 100% / 98.8% / 0% | kept |
| 3 | Are repeat scans near-duplicates? | NN distance analysis | - | same slice other mpr 1.06 vs adjacent slice 1.30 vs other person 6.79; 0/120 exact copies | kept |
| 4 | Leakage gradient with a CNN | `configs/resnet18_{random_image,scan_level,subject_level,subject_level_age60}_binary_s*` | 0-2 | 1.000 / 0.994 / 0.777 / 0.622 | kept |
| 5 | Inflation with CI | `scripts/inflation.py`, `scripts/seed_summary.py` | 0-2 | +0.223 ± 0.010 [+0.165, +0.289] | kept |
| 6 | Age confound | `scripts/age_checks.py`, `scripts/tabular_checks.py` | 0-2 | age alone 0.820 all, chance at >= 60; nWBV AUROC 0.904 / 0.705 | kept |
| 7 | Accuracy vs slice position | `scripts/slice_position.py`, `scripts/bin_contrast.py` | 0-2 | flat; 120-129 best, 100-109 worst (+0.04 to +0.10, exploratory) | kept |
| 8 | Attribution maps | `scripts/attribution.py` (Grad-CAM, IG), `configs/attr_*` | 0 | IG: ventricles + posterior skull; Grad-CAM too coarse | kept (qualitative) |
| 9 | Border-only probe | `scripts/shortcuts.py` | 0-2 | AUROC 0.66 / 0.60 at >= 60 | kept |
| 10 | Head position and size probe | `scripts/shortcuts.py` | 0-2 | AUROC 0.63 / 0.55 | kept (one line) |
| 11 | Mean intensity only | `scripts/shortcuts.py` | 0-2 | AUROC 0.76 / 0.56 | repo only (covered by 12) |
| 12 | Intensity histogram only | `scripts/shortcuts.py` | 0-2 | AUROC 0.880 / 0.690 | kept |
| 13 | Brain-only vs skull-only CNN | `configs/mask_{inner,rim}_*` | 0-2 | brain 0.877 / 0.673; skull 0.720 / 0.497 | kept |
| 14 | Does the CNN add to age + nWBV? | `scripts/incremental_value.py` | 0-2 (+ EfficientNet) | gain -0.009 to +0.005, all CIs include 0 | kept |
| 15 | Attention-MIL | `src/mil.py`, `configs/mil_*`, `scripts/mil_summary.py` | 0-2 | AUROC 0.856 ± 0.011 / 0.646 ± 0.047; near-uniform attention | kept (negative) |
| 16 | Second backbone | `configs/effb0_*` | 0-2 | EfficientNet-B0 AUROC 0.865 ± 0.013 | kept |
| 17 | What the score correlates with | `scripts/score_correlates.py` | 0-2 | in healthy subjects rho -0.7 with nWBV, +0.7 with age | kept |
| 18 | Shuffled-label control | `configs/shuffled_*` | 0-1 random, 0-2 subject | 1.000 vs 0.51-0.54 | kept |
| 19 | Kaggle-style 4-class | `configs/resnet18_*_4class_*` | 0-1 random, 0-2 subject | 0.999 accuracy vs 0.39-0.47 balanced accuracy | kept |
| 20 | CNN regresses nWBV | `scripts/regress_target.py` (`regress_nwbv.py` is a thin wrapper) | 0-2 (+ age >= 60 seed 0) | r = 0.94; as dementia score AUROC 0.89 / 0.67 (0.70 trained at >= 60) | kept |
| 21 | Test-retest reliability | `scripts/reliability.py` | 0-2 | ICC 0.98; one scan as good as all | kept |
| 22 | Leakage dose-response | `configs/leak{1,3,10,61}_*` | 0-2 | AUROC 0.872 -> 0.902 (1) -> 0.917 (3) -> 0.953 (10) -> 0.979 (61) | kept |
| 23 | Brain age | `scripts/regress_target.py --target age --healthy-only`, `scripts/brainage_summary.py` | 0-2 | r 0.93, MAE ~7 y; demented +1.5 to +2.5 y older at >= 60 (CI incl. 0 in 2/3); adds nothing to age + nWBV | kept (negative) |
| 24 | Learning curve | `configs/lc{25,50}_*` | 0-2 | AUROC 0.819 / 0.828 / 0.872 | kept |
| 25 | Smoke tests | `configs/smoke_*` | - | pipeline checks on 20 subjects | repo only |

Planned but not run: a 3-class task (0 / 0.5 / >= 1) was prepared in `src/data/parse.py` and never trained (time went to
the binary audit); shuffled-label and 4-class random-split seed 2 were not run (both seeds gave 1.000 / 0.999, so a
third would not change anything); EfficientNet was not run on the leaky splits or the age >= 60 cohort.

---

## 6. What went wrong, dead ends and negative results

**Errors in code that were caught and fixed** (full entries in the AI-use log, appendix C):
1. The flip augmentation first mirrored the image width, which swaps front and back of the head (slices lie sideways);
   caught by viewing images; fixed to flip the height axis.
2. PCA with 256 components crashed on the 100-sample smoke subset; components are now capped by the sample count.
3. `.gitignore` pattern `data/` also hid `src/data/` (the parser); caught in `git status` before the first commit.
4. Attribution region shares did not sum to 1 because all-zero Grad-CAM maps counted as zeros; now excluded.
5. MIL attention weights were normalised over three seeds at once (3x too large); caught because band means could not
   all exceed 1.

**Negative or null results (reported as findings):** no border/position shortcut; the skull carries nothing at age >= 60;
attention-MIL does not beat averaging; brain-age gap is weak; the CNN adds nothing to age + nWBV.

**Process issues:** the laptop was paused or went offline several times (runs were made resumable: `scripts/sweep.py`
skips finished configs, and NOTES.md held a resume checkpoint each time); a Kaggle CLI dependency (`six`) was missing;
non-interactive `git push` cannot sign in, so pushes run from the user's terminal.

**Choices made after seeing data** (flagged in the write-up): the 120-129 vs 100-109 band contrast; the 6 px rim width.

---

## 7. Guide to the repository

| path | what it is |
|---|---|
| `src/data/parse.py` | filename parser, class map, task label maps (binary / 3class / 4class) |
| `src/splits.py` | `make_folds` for the four splits, `inner_val_split`, subject-fold table; CLI writes `results/splits/` |
| `src/train.py` | config-driven 5-fold CNN training; options: `arch` (resnet18 / efficientnet_b0), `input_mask`, `shuffle_subject_labels`, `leak_slices_per_test_subject`, `train_subject_frac`, `save_checkpoints` |
| `src/mil.py` | attention-MIL over the slices of a scan |
| `src/evaluate.py` | slice and subject metrics, aggregation rules, majority baseline, subject bootstrap CIs |
| `scripts/audit_data.py`, `cache.py`, `masks.py` | data audit, uint8 image caches (128 / 224 px), head-region masks |
| `scripts/baselines.py` | raw-pixel k-NN and logistic regression probes |
| `scripts/sweep.py` | runs a list of configs, skips finished ones |
| `scripts/inflation.py`, `seed_summary.py` | paired inflation with CIs; seed summary |
| `scripts/age_checks.py`, `tabular_checks.py` | age and nWBV classifiers |
| `scripts/slice_position.py`, `bin_contrast.py`, `attribution.py` | Task 2 |
| `scripts/shortcuts.py` | Task 3 probes |
| `scripts/incremental_value.py`, `score_correlates.py`, `reliability.py` | what the CNN score adds and tracks |
| `scripts/regress_target.py` (+ `regress_nwbv.py`), `brainage_summary.py`, `mil_summary.py` | regression, brain age, MIL summary |
| `configs/` | one YAML per run; the file name is the run name |
| `results/<run>/` | `config.yaml`, `metrics.json`, `predictions.csv.gz`, `curves.png`, confusion matrices |
| `results/*.md` | summary tables quoted in the write-up |
| `tests/` | 21 pytest tests for splits and metrics |
| `README.md` | results summary and the full reproduce sequence |
| `NOTES.md`, `WORK_LOG.md`, `AI_LOG.md` | lab notebook, research log, AI-use log (appendices below) |

**Reproduce:** see `README.md` (setup, data download, cache, tests, then one block per task). Every run is one command
with a config and a fixed seed; outputs go to a run folder; re-running a sweep skips finished runs.

---

## 8. Questions an interviewer is likely to ask

* *Why is the random split 1.000 and not, say, 0.95?* Every test slice has its neighbouring slices and the same slice
  from 2-3 repeat scans in training; the k-NN finds the same person 100% of the time. The shuffled-label control shows
  the CNN can reach 1.000 with no disease information at all.
* *Why does the scan-level split still leak?* Repeat `mpr` scans of a session are near-identical (distance 1.06 vs 6.79
  to other people), so holding out one scan still leaves its copies in training.
* *Is 0.777 the true performance?* It is the honest performance of this pipeline on these people, but most of it is
  age; at age >= 60 it is ~0.62 and the CNN adds nothing beyond age + nWBV.
* *Why not just control for age with a covariate?* Covariates need a model of how age enters the image; the age-matched
  cohort is assumption-light. The incremental-value test does the covariate version and agrees.
* *Why bootstrap over subjects?* Slices of one person are not independent; resampling slices fakes a sample size of
  86k and gives CIs far too narrow.
* *How do you know the CNN learned atrophy?* Four consistent signs: a histogram of brightness matches it; a network
  trained only on volume matches it; its score correlates with volume even in healthy people; it adds nothing to age +
  nWBV. It is a consistency argument, not proof of mechanism.
* *What would change your conclusion?* A model on more subjects or 3D data that beats age + nWBV at age >= 60 with a CI
  excluding 0; external validation on another cohort.
* *What did the AI get wrong?* See section 6 and appendix C; e.g. the flip augmentation that swapped front and back.

---

## Appendices

Appendix A is the dated research log (`WORK_LOG.md`), appendix B the lab notebook (`NOTES.md`, newest first), and
appendix C the AI-use log (`AI_LOG.md`), copied in full below.


---

## Appendix A. Research log (WORK_LOG.md)

## Work log (research record)

### 2026-12-12 - Dataset audit and pipeline set-up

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

### 2026-12-12 - Raw-pixel memorisation probes (Task 1)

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

### 2026-12-15 - Why the scan-level split leaks as much as the random split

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

### 2026-12-15 - ResNet-18 on the four splits (3 of 4 finished)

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

### 2026-12-16 - Task 1 leakage gradient complete (ResNet-18, seed 0) and the age confound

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

### 2026-12-16 - Task 2, first look: performance vs slice position (seed 0)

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

### 2026-12-16 - Task 1 with three seeds (0, 1, 2)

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

### 2026-12-16 - Task 2: slice position across three seeds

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

### 2026-12-16 - Task 2: attribution maps on held-out subjects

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

### 2026-12-17/18 - Task 3: shortcuts, confounds and masking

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

### 2026-12-18 - Does the CNN add anything beyond age and brain volume?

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

### 2026-12-18 - Masking at age >= 60 completed to 3 seeds

| input (age >= 60, subject split) | subject bal. acc | subject AUROC |
|---|---|---|
| full image (3 seeds) | 0.622 +/- 0.030 | 0.643 +/- 0.026 |
| inner head only (3 seeds) | 0.623 +/- 0.019 | 0.673 +/- 0.012 |
| scalp/skull rim only (3 seeds) | 0.508 +/- 0.021 | 0.497 +/- 0.009 |

The single-seed result holds: the rim alone is at chance once age is matched; the brain region alone is at least as
good as the full image.

### 2026-12-19 - Attention-MIL over the slices of a scan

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

### 2026-12-19 - Second backbone: EfficientNet-B0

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

### 2026-12-19 - What the CNN's "dementia score" tracks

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

### 2026-12-19 - Shuffled-label control, Kaggle-style 4-class, nWBV regression (seed 0)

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

### 2026-12-19 - Test-retest reliability of the CNN score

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

### 2026-12-19 - Extra seeds for the shuffled-label, 4-class and nWBV-regression results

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

### 2026-12-19 - Leakage dose-response (seed 0; more seeds queued)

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

### 2026-12-19 - Brain age from healthy brains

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

### 2026-12-19 - Learning curve (how many subjects does the CNN need?)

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

### 2026-12-19 (night) - Leakage dose-response, all 3 seeds; summary figure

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


---

## Appendix B. Lab notebook (NOTES.md, newest entries first)

## NOTES (dated lab notebook)

### 2026-12-19 22:30 IST - ALL EXPERIMENTS FINISHED (final)
Last runs (dose-response seeds 1-2 for 3 and 61 images) done. Write-up rewritten with all results and Figure 1
(`results/summary_figure.png`); full project document `report/PROJECT_DOCUMENT.md` (appendices added at the end).

### 2026-12-19 03:30 IST - ALL PLANNED EXPERIMENTS FINISHED
MIL 6/6 and EfficientNet-B0 3/3 done and written up (WORK_LOG, write-up, README). Nothing queued. Remaining work is the
report (Priyanshu, evening of 19 Dec): rewrite in own voice, check references.

### 2026-12-19 01:10 IST - HOLD by request (resume only when told; 11:30 plan cancelled unless told)
Resumed for ~1 min and stopped again; nothing new finished. Still to run (delete any partial folder first):
mil_subject_level_binary_s2, mil_subject_level_age60_binary_s1, s2; effb0_subject_level_binary_s0, s1, s2.
Age >= 60 masking 3-seed summary is now in WORK_LOG and the write-up.

### 2026-12-18 22:57 IST - PAUSED again by request (resume only when told)
Finished since the first pause: age >= 60 masking s2 (inner, rim) -> masking now 3 seeds; MIL age60_s0 and subject_level s1.
- mask_inner_subject_level_age60_binary_s1: bacc 0.601 AUROC 0.660
- mask_inner_subject_level_age60_binary_s2: bacc 0.633 AUROC 0.683
- mask_rim_subject_level_age60_binary_s1: bacc 0.488 AUROC 0.497
- mask_rim_subject_level_age60_binary_s2: bacc 0.531 AUROC 0.506
- mil_subject_level_binary_s1: bacc 0.744 AUROC 0.844
- mil_subject_level_age60_binary_s0: bacc 0.646 AUROC 0.677
Cut off (delete partial folder, rerun): mil_subject_level_binary_s2, effb0_subject_level_binary_s0.
Not started: mil age60 s1, s2; effb0 s1, s2. WORK_LOG + write-up already have the incremental-value section; masking/MIL not yet written up; nothing committed today.

### 2026-12-18 17:10 IST - PAUSED by request (resume only when told). Checkpoint
Finished:
- `scripts/incremental_value.py` -> `results/incremental_value/*.md`: CNN score stacked on age + nWBV adds nothing
  measurable (gain -0.009 to +0.005 AUROC over 9 runs; all bootstrap CIs include 0).
- Age >= 60 masking: inner s1, rim s1 done (s0 done earlier).
- Attention-MIL (`src/mil.py`): mil_subject_level_binary_s0 done: subject bal. acc 0.800 [0.7496019198767693, 0.8471765634220764], AUROC 0.857 [0.8161527261841588, 0.8951181356097087].
- EfficientNet-B0 option in `src/train.py` (`arch: efficientnet_b0`), smoke-tested; configs `configs/effb0_*`.
Cut off (delete the partial folder, then rerun):
- mask_inner_subject_level_age60_binary_s2 (partial), mask_rim_subject_level_age60_binary_s2 (not started).
- mil_subject_level_age60_binary_s0 (partial); mil s1, s2 and age60 s1, s2 not started.
- effb0_subject_level_binary_s0-2 not started.
Not yet written up: WORK_LOG section, write-up paragraph, README commands, commit/push. Hard stop for new runs: noon 19 Dec.

### 2026-12-18 - Task 3 finished; write-up from now on
- All masking runs and shortcut probes had finished before the laptop went offline on 12-17; the GitHub sign-in in the
  Terminal panel worked and the push went through.
- Added `scripts/tabular_checks.py` (age / nWBV classifiers, CPU, seconds) to interpret the histogram result; no new
  GPU runs from today.
- Mask experiment budget: age >= 60 masking has one seed only (stated in the write-up).
- Write-up draft: `report/writeup.md`. README now carries the result tables and the full reproduce sequence.

#### Methods in plain words (Task 3)
- **Shortcut probe:** a simple classifier sees only one crude property of the slice (its border pixels, its brightness
  histogram, where the head sits); if that alone predicts the label, a CNN could exploit it without learning anatomy.
- **Region masking:** retrain the CNN with everything outside one region set to black; if accuracy holds with the brain
  alone and collapses with the skull ring alone, the skull is not what the model needs.
- **nWBV:** normalised whole-brain volume from the OASIS table, the brain's share of intracranial volume; it falls with
  both age and dementia, so it is a one-number summary of atrophy.

### 2026-12-16 (evening) - Task 1 x 3 seeds and Task 2 done
- Seeds 1 and 2 finished (the laptop went offline after they ended; nothing was lost). Seed summary:
  `results/inflation_resnet18_binary_seeds.md` (`scripts/seed_summary.py`). Inflation +0.22 (sd 0.01).
- Task 2: `scripts/slice_position.py`, `scripts/bin_contrast.py`, `scripts/attribution.py`; results in WORK_LOG.
  The 120-129 vs 100-109 contrast was chosen after looking at the seed-0 curve: report it as exploratory.
- New config option `save_checkpoints` (weights in `results/<run>/checkpoints/`, git-ignored, about 45 MB per fold).
- Next (Task 3, only if it fits before 18 Dec): (a) border-only / intensity-histogram-only / head-mask-geometry-only
  classifiers on subject splits; (b) CNN on brain-only (rim and background zeroed) vs rim-only inputs, to test the
  posterior-rim pattern seen in the IG maps. (b) needs a skull-strip; the threshold+erosion mask is crude.
- From 18 Dec: write-up first. Draft outline from WORK_LOG.

#### Methods in plain words (Task 2)
- **Per-bin evaluation:** the same trained model scores each subject using only the slices from one 10-slice band;
  comparing bands shows where in the brain the usable signal sits, without training new models.
- **Paired bin contrast:** for the same resampled subjects, AUROC from band A minus AUROC from band B; pairing removes
  the subject-sampling noise that both bands share.
- **Grad-CAM:** weights the last convolutional feature maps by how much each raises the class score; cheap but only
  as sharp as the 4 x 4 feature grid.
- **Integrated gradients:** adds up the gradient along a straight path from a black image to the real one, giving a
  per-pixel share of the score; sharp but depends on the baseline and on pixel brightness.

### 2026-12-16 - Task 1 seed 0 complete
- All 4 ResNet-18 runs finished; `results/inflation_resnet18_binary_s0.md` written; age checks in
  `results/age_confound_checks.json` (`scripts/age_checks.py`).
- Headline: random/scan splits inflate subject balanced accuracy by +0.22 [+0.17, +0.28]; age alone gets 0.82 on the
  full cohort; at age >= 60 the CNN gets 0.60-0.65.
- Next: seeds 1 and 2 for the 4 ResNet configs (~75 min each seed), then Task 2 (accuracy vs slice index from the
  existing predictions.csv: no new training needed for the first look).
- Decision: predictions.csv files are committed gzipped (`predictions.csv.gz`, pandas reads them directly); the plain
  CSVs are git-ignored to keep the repo small.

### 2026-12-15 (about 17:05 IST) - STOPPED again at the user's request
- Finished (metrics.json present): resnet18_random_image_binary_s0, resnet18_scan_level_binary_s0,
  resnet18_subject_level_age60_binary_s0.
- Interrupted: resnet18_subject_level_binary_s0 in fold 1 (restarts from fold 0, about 17 min). Inflation table not run.
- Resume command (one line, PowerShell, from the repo root):
  `.venv\Scripts\python.exe -u scripts\sweep.py --glob "configs/resnet18_*_binary_s0.yaml" *> results\log_sweep_task1_s0.txt; .venv\Scripts\python.exe -u scripts\inflation.py --runs results/resnet18_random_image_binary_s0 results/resnet18_scan_level_binary_s0 results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_age60_binary_s0 --reference results/resnet18_subject_level_binary_s0 --out results/inflation_resnet18_binary_s0.md`
- Seen: age >= 60 run chose epochs 6,1,1,5,3 on the inner validation (very early in two folds): the model overfits
  fast when subjects are held out; worth a note, not a fix.

### 2026-12-15 - Task 1 sweep resumed (about 16:05 IST)
- Running in the background: the 4 ResNet-18 configs, then `scripts/inflation.py` (log files `results/log_sweep_task1_s0.txt`,
  `results/log_inflation.txt`). If stopped again, the resume command below still applies (finished configs are skipped;
  a config stopped mid-way restarts from fold 0).
- Resolved the open question from 12-12: same-slice mpr repeats are as close as adjacent slices (median 1.06 vs 1.30,
  other subjects 6.79; 0/120 exact copies). See WORK_LOG 2026-12-15.

### 2026-12-12 (about 16:30 IST) - Task 1 runs STOPPED at the user's request

#### Resume checkpoint
- **Finished:** raw-pixel baselines, all 4 splits x {k-NN, logistic regression}, seed 0 -> `results/baselines/`
  (log: `results/log_baselines.txt`, summary: `results/baselines/summary_binary_px64.csv`).
- **Interrupted:** `resnet18_random_image_binary_s0` was in fold 3 of 5 (no metrics.json; the folder holds only
  config/folds; it restarts from fold 0 on resume). The other three ResNet configs had not started.
- **Resume command** (skips anything with metrics.json):
  `.venv\Scripts\python.exe -u scripts\sweep.py --glob "configs/resnet18_*_binary_s0.yaml" *> results\log_sweep_task1_s0.txt`
- **Then:** `python scripts/inflation.py --runs results/resnet18_random_image_binary_s0 results/resnet18_scan_level_binary_s0
  results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_age60_binary_s0
  --reference results/resnet18_subject_level_binary_s0 --out results/inflation_resnet18_binary_s0.md`
  (paired subject bootstrap of the inflation; written while the baselines ran, tested on the smoke runs).
- Not committed yet: baseline predictions.csv files are ~10 MB each; decide before pushing whether to commit them
  or only metrics.json.

#### Seen in the baselines (details in WORK_LOG.md)
- k-NN on raw 64 px pixels: subject-level balanced accuracy 1.000 on the random split, 0.994 on the scan-level split,
  0.558 on the subject split. The nearest training image belongs to the same subject for 100% / 98.8% / 0% of test images.
- Open question: the median nearest-neighbour distance is the same (0.87) for random and scan-level splits, although the
  scan-level split removes the adjacent slices of the same scan. Check whether the mpr repeats in this Kaggle export are
  near-identical copies (compare nn_dist distributions; look for exact duplicates across mpr-N). Don't claim either way yet.

### 2026-12-12 - Setup finished; ready for the first real runs

#### State
- Environment: `.venv` (Python 3.11.9), torch 2.11.0+cu128, CUDA available on the RTX 4060 Laptop GPU.
- Data: `data/raw/Data/<class>/` (86,437 JPEGs, read-only), `data/demographics/oasis_cross-sectional.csv`,
  `data/index.csv`, `data/cache/{images_128.npy, images_224.npy, meta.csv}`.
- `pytest`: 21 passed on synthetic AND real metadata. Smoke runs for random_image and subject_level passed;
  `python -m src.evaluate results/smoke_*` reproduces the training-time metrics from predictions.csv.
- One full-data epoch (128 px, 55k training images) takes about 23 s.
- Setup was paused about two hours at the user's request (download stopped at 560 MB, resumed fine).

#### Next (suggested order for tonight)
1. `python scripts/baselines.py --task binary --seeds 0` (raw-pixel k-NN + logistic regression on all 4 splits, minutes).
2. `python scripts/sweep.py --glob "configs/resnet18_*_binary_s0.yaml"` (4 configs, about 17 min each, ~70 min).
3. Then seeds 1 and 2 of the same configs (copy the yaml, change `seed` and `run_name`).

#### Decisions (one line each, with the reason)
- Main task binary CDR 0 vs >= 0.5: Moderate has only 2 subjects, so 4-class per-class numbers would be meaningless.
- Secondary task 3class (0 / 0.5 / >= 1): keeps the very-mild distinction, which is the clinically hard case.
- Age >= 60 split: Non Demented median age is 43.5 vs 77-78 for demented; at >= 60 the classes are 85 vs 81 subjects.
- random_image split uses StratifiedKFold: identical to StratifiedGroupKFold with one image per group, much faster.
- scan_level split groups by subject+session+mpr: separates repeat acquisitions while letting a subject span folds.
- Epoch selection on an inner validation split with the same grouping as the outer split: no test peeking, and a
  leaky outer split also gets a leaky inner split, so the comparison changes only one thing.
- Pad to square then resize: keeps the anatomy's aspect ratio (rejected: stretching to square). Cost: half of each
  128 px image is padding. Judgment call; a non-square 64 x 128 / 112 x 224 input is a possible later improvement.
- Augmentation: left-right mirror (image HEIGHT axis, see AI_LOG) and shifts up to 6%; no rotation or intensity
  changes, to keep the leakage comparison about the split, not about augmentation.
- Class-weighted cross-entropy ("balanced"): the binary task is about 78% / 22% at image level.
- ResNet-18 with the pretrained RGB stem summed to one channel: standard way to reuse ImageNet weights on grayscale.
- Demographics: Age/CDR/MMSE from the MR1 row of the cross-sectional table for every subject.

#### Methods in plain words (for the interview)
- **Subject-level bootstrap CI:** resample subjects (not slices) with replacement 1,000 times and recompute the metric;
  the 2.5th-97.5th percentiles give the CI. Slices of one person are correlated, so resampling slices would pretend we
  have 86k independent samples and give far too narrow intervals.
- **Raw-pixel k-NN probe:** classify each test image by the labels of its 5 most similar training images in plain
  pixel space. It cannot learn anatomy, so if it scores near-perfectly on a split, that split leaks near-copies.
- **Nearest-neighbour same-subject rate:** for each test image, check whether its single closest training image
  belongs to the same person. A high rate means the test set is answered by lookup of the same brain.
- **Inner validation split:** the training folds are split again (same grouping rule) to pick the epoch, so the
  reported test fold never influences any choice.
- **Mean-probability aggregation:** a subject's prediction is the average of its slice probabilities; majority vote
  and top-20% mean are reported beside it to show the conclusion does not hinge on the rule.

#### Open questions / things not to trust yet
- The 2:1 image frame and slice range 100-160 come from the dataset author's preprocessing; how they map to the
  original OASIS volumes is not verified.
- The demographics come from a Kaggle mirror of the OASIS table, not the official download; spot-check a few rows
  against oasis-brains.org before citing.
- The 19 subjects with two sessions are all Non Demented; they add near-duplicate pairs only to one class.


---

## Appendix C. AI-use log (AI_LOG.md)

## AI-use log

Real events only: what the AI produced -> what was wrong -> how it was caught -> the fix.
The AI assistant used for code and setup was Claude (Anthropic), via the Claude desktop app.

### 2026-12-12 - Wrong flip axis in the training augmentation
- **Produced:** `src/train.py` augmentation "random horizontal flip" (`x.flip(-1)`), written before any image had been looked at, on the assumption that the image width is the left-right axis of the head.
- **What was wrong:** the slices are 496 x 248 axial images in which the head lies sideways: anterior-posterior runs along the width, left-right along the height. A width flip swaps the front and back of the brain, which is not an anatomically plausible augmentation (a left-right mirror is).
- **How it was caught:** the data audit measured size 496 x 248, which prompted viewing a sample (`Mild Dementia/OAS1_0028_MR1_mpr-1_130.jpg`): frontal lobe on the right, occipital on the left, hemispheres split by a horizontal midline. Caught before any training run.
- **Fix:** flip the height axis instead (`x.flip(-2)`), with a comment explaining the orientation.

### 2026-12-12 - Baseline crashed on small data (fixed PCA size)
- **Produced:** `scripts/baselines.py` logistic-regression probe with `PCA(n_components=256)` hard-coded.
- **What was wrong:** PCA cannot have more components than training samples; on the 20-subject smoke subset (100 training images per fold) it raised `ValueError: n_components=256 must be between 0 and min(n_samples, n_features)=100`.
- **How it was caught:** the Step 5 smoke test of the baselines script crashed on its first logistic-regression fold.
- **Fix:** `n_components = min(256, n_train - 1, n_features)`. The full-data runs (about 69k training images) are unaffected.

### 2026-12-12 - .gitignore would have left the parser out of the repo
- **Produced:** `.gitignore` with the pattern `data/` to exclude the dataset folder.
- **What was wrong:** an unanchored `data/` matches a `data` directory at any depth, so it also ignored `src/data/` (the filename parser). The pushed repo would not have run.
- **How it was caught:** reviewing `git status` before the first commit; `src/data/parse.py` was missing from the staged files.
- **Fix:** anchored the pattern to the repo root (`/data/`) and re-staged; checked `src/data/` is now tracked.

### 2026-12-16 - Attribution region shares did not add up (all-zero Grad-CAM maps)
- **Produced:** `scripts/attribution.py` computing, per slice, the share of attribution in background / head rim / inner head as `region_sum / (total + 1e-12)`, then averaging per slice bin.
- **What was wrong:** Grad-CAM returns an all-zero map when a slice has no positive evidence for the target class. Those slices got shares of 0 / 0 / 0, which dragged the bin means down: in the smoke test the three Grad-CAM shares summed to 0.59-0.90 instead of 1.
- **How it was caught:** checking that the shares in the smoke-test table sum to 1 per row.
- **Fix:** all-zero maps get undefined (NaN) shares and are excluded from the means; the script prints how many slices were excluded. Rows now sum to 1.

### 2026-12-19 - MIL attention weights normalised over the wrong group (3x too large)
- **Produced:** `scripts/mil_summary.py` computing a "relative attention" per slice as attention x (number of slices in the scan), so that 1.0 means uniform weight. The slice count came from `groupby("scan_id").transform("size")` on the attention tables of all three seeds concatenated.
- **What was wrong:** each scan appears once per seed, so the group size was 183 instead of 61 and every relative weight was three times too large (band means 2.2-3.4 where they must average 1).
- **How it was caught:** the band means could not all be above 1 if the weights per scan sum to 1; checked by reading the first summary table.
- **Fix:** group by (seed, scan_id). Band means now range 0.74-1.13 around 1.
