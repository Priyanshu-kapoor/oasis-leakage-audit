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
