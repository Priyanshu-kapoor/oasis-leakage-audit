# How much does the split inflate Alzheimer's MRI classification? A leakage and confound audit of the Kaggle OASIS slices

Priyanshu Kapoor · draft of 18 December 2026 · code and all numbers: https://github.com/Priyanshu-kapoor/oasis-leakage-audit

**Summary.** On the Kaggle OASIS slices a ResNet-18 scores a perfect 1.000 when images are split at random, and
0.777 balanced accuracy when whole subjects are held out: a +0.22 inflation (95% CI +0.17 to +0.29) caused by repeat
scans of the same person being near-duplicates. Even the honest number is mostly age: age alone scores 0.82, and among
subjects aged 60 or more the CNN reaches only about 0.62. A brightness histogram with no spatial information matches
the CNN, which suggests it has learned global atrophy rather than a localised disease pattern.

## 1. Question and data

The Kaggle "OASIS Alzheimer's Detection" dataset (86,437 axial JPEG slices from OASIS-1) is often used to report
near-perfect dementia classification. I asked how much of such a number survives when the evaluation respects the
fact that the unit of independence is the person, and how much is explained by a confound.

I measured the data before designing anything (`results/data_audit.md`): 347 subjects, 1,417 scans, exactly 61 slices
per scan (indices 100-160), 496 x 248 px. Most subjects have 3-4 repeat acquisitions (`mpr-N`) of one session; 19
have a second session. Subjects per class: Non Demented 266, Very mild 58, Mild 21, Moderate 2. With 2 Moderate
subjects no per-class claim is possible, so the main task is binary, CDR 0 vs CDR >= 0.5 (266 vs 81 subjects).
Joining the OASIS-1 demographics table (all 347 matched; folder labels agree with the table's CDR for all 200 subjects
that have one) exposed a severe confound: median age 43.5 for non-demented vs 77-78 for demented subjects. Restricting
to age >= 60 leaves a nearly balanced 85 vs 81 subjects.

## 2. Methods

**Splits (5-fold, stratified by label; only the grouping changes).** *Random image*: any slice anywhere.
*Scan level*: all slices of one acquisition together, but a subject's repeat scans may fall in different folds.
*Subject level*: everything from a subject in one fold (`StratifiedGroupKFold`). *Subject level, age >= 60*.
Subject-to-fold tables are saved in `results/splits/`.

**Models.** (i) Raw-pixel probes: 5-nearest-neighbour and logistic regression (PCA-256) on 64 x 64 pixels; they
cannot learn anatomy, so high accuracy means lookup of near-copies. (ii) ResNet-18 (ImageNet weights, one-channel
stem), 128 px, 8 epochs, class-weighted loss, flip and shift augmentation, AMP. The epoch is chosen on an inner
validation split grouped like the outer split, so no test fold influences training. Three seeds (seed changes folds
and initialisation).

**Scoring.** Slice level, and subject level by averaging slice probabilities (majority vote and top-20% mean as
checks). Balanced accuracy, macro-F1, AUROC and confusion matrices, always beside the majority-class baseline (0.5
balanced accuracy). 95% CIs by bootstrap over subjects (1,000 resamples), never over slices. Inflation is the paired
difference to the subject-level run on the same resampled subjects.

## 3. Results

### 3.1 Leakage gradient (Task 1)

| split | slice bal. acc | subject bal. acc | subject AUROC | inflation of subject bal. acc |
|---|---|---|---|---|
| random image | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | +0.223 ± 0.010 [+0.165, +0.289] |
| scan level | 0.984 ± 0.009 | 0.994 ± 0.006 | 1.000 | +0.217 ± 0.008 [+0.155, +0.275] |
| **subject level** | 0.745 ± 0.007 | **0.777 ± 0.010** [0.709, 0.835] | **0.872** [0.821, 0.912] | reference |
| subject level, age >= 60 | 0.580 ± 0.012 | 0.622 ± 0.030 [0.524, 0.730] | 0.643 [0.534, 0.759] | |

ResNet-18, mean ± sd over 3 seeds [envelope of per-seed subject-bootstrap 95% CIs].

* **The split, not the model, produces the perfect score.** A random-image split gives 1.000 and inflates subject
  balanced accuracy by +0.22 over the honest subject split. The pixel k-NN shows the mechanism without any deep
  learning: 1.000 on the random split, 0.994 on the scan-level split, 0.558 [0.516, 0.601] on the subject split,
  and its nearest training image is the same person for 100%, 98.8% and 0% of test slices.
* **The random split scores perfectly on meaningless labels.** With labels shuffled across subjects (each person keeps
  one random label), ResNet-18 still reaches 1.000 on the random split and 0.505 on the subject split. A perfect score
  on a random split is therefore no evidence of disease detection.
* **The headline 4-class number.** In the 4-class form usually reported for this dataset, the random split gives
  0.999 slice accuracy; the subject split gives 0.691 accuracy but 0.44 balanced accuracy, and neither Moderate subject
  is recognised (there are only two).
* **Holding out scans is not enough.** The scan-level split removes almost none of the inflation because repeat
  acquisitions are near-duplicates: the same slice of another `mpr` is as close in pixel space as the adjacent slice
  of the same scan (median distance 1.06 vs 1.30, other people 6.79; none are byte copies).
* **Slice vs subject scoring did not inflate the honest number** (0.745 slice vs 0.777 subject); here the inflation
  comes from the split.

### 3.2 The age confound

A logistic regression on **age alone** reaches subject balanced accuracy 0.820 [0.777, 0.860] (AUROC 0.845) on the
full cohort, higher than the CNN. Among subjects aged >= 60 age alone is at chance (0.47-0.52), and the CNN reaches
0.62-0.65 (full-cohort models scored on those subjects: 0.622-0.652; models trained only on them: 0.622 ± 0.030).
So most of the honest 0.78 is explainable by age, and the image signal beyond age is real but modest: the CIs at
age >= 60 exclude chance by only a few points.

### 3.3 Slice position (Task 2)

Scoring each subject from one 10-slice band at a time, subject AUROC is flat within uncertainty (full cohort
0.81-0.86 per band, all slices 0.87). In every seed and cohort the band at the basal ganglia and third ventricle
(slices 120-129) was the best and the skull-base band (100-109) the worst, by +0.04 to +0.10 AUROC (paired CI
excluding 0 in 5 of 9 comparisons). I chose those two bands after seeing the first seed, so this is exploratory.
Integrated-gradients maps on held-out subjects outline the lateral ventricles in the upper bands and also highlight
the posterior skull arc in every band; Grad-CAM (4 x 4 cells) is too coarse to localise anything. The maps are
descriptive only.

### 3.4 Shortcuts and masking (Task 3)

Each probe sees one crude property of the slice and uses the same subject folds (subject AUROC, 3 seeds):

| input | all subjects | age >= 60 |
|---|---|---|
| 4 px image border (mostly background) | 0.66 | 0.60 (CI includes 0.5) |
| head position and size (mask area, centroid, box) | 0.63 | 0.55 (CI includes 0.5) |
| 32-bin intensity histogram | **0.880** [0.832, 0.921] | **0.690** [0.593, 0.782] |
| nWBV, one atrophy number from the OASIS table | 0.904 [0.873, 0.935] | 0.705 [0.620, 0.787] |
| ResNet-18, full image | 0.872 [0.821, 0.912] | 0.643 [0.534, 0.759] |
| ResNet-18, brain region only (scalp/skull and background zeroed) | 0.877 ± 0.011 | 0.673 ± 0.012 |
| ResNet-18, scalp/skull ring only | 0.720 ± 0.009 | 0.497 ± 0.009 |

* **No border or head-position shortcut.** Borders and head position/size carry a little information that fades at age >= 60:
  they track age, not dementia.
* **The skull is not needed.** Zeroing everything but the brain leaves performance unchanged; the skull ring alone is
  at chance once age is matched. The posterior-skull highlight in the attribution maps is not a disease shortcut.
* **A brightness histogram matches the CNN.** With no spatial information at all, the share of dark CSF versus
  tissue predicts as well as ResNet-18, and better at age >= 60; the single table value nWBV does as well again. The
  CNN's accuracy is therefore consistent with it having learned global atrophy, which mixes ageing and dementia,
  rather than a localised pattern. This is a consistency argument, not proof of what the network uses.

**Does the CNN add anything beyond age and brain volume?** Stacking the CNN's subject score onto age + nWBV in a
logistic regression on the same folds changed AUROC by -0.009 to +0.005 across 9 runs (3 seeds x full cohort, full
cohort scored at age >= 60, models trained at age >= 60); every subject-bootstrap CI includes 0. On these slices the
CNN is, in effect, a global-atrophy estimator.

**Learning the slice weighting does not help.** An attention-MIL model that weights the 61 slices of a scan itself
(Ilse et al., 2018) ties with simple averaging: subject AUROC 0.856 ± 0.011 vs 0.872 ± 0.006 (age >= 60: 0.646 vs
0.643). Its learned weights are close to uniform (0.74-1.13 of uniform), lowest at the skull base, consistent with 3.3.

**Not architecture-specific.** EfficientNet-B0 on the same folds reaches subject AUROC 0.865 ± 0.013 (balanced
accuracy 0.767 ± 0.030) and likewise adds nothing over age + nWBV (gain -0.001 to +0.002).

**What the score tracks.** Among healthy (CDR 0) subjects alone, where there is nothing to detect, the CNN's
dementia score correlates with brain volume (Spearman rho -0.68 to -0.74) and age (+0.63 to +0.74): it is an atrophy
score that also fires in healthy ageing. The age >= 60 model keeps the atrophy correlation (-0.44) but loses most of the
age one (+0.11).

**A volume-measuring network classifies as well.** A ResNet-18 trained only to regress nWBV from the slices predicts
it with r = 0.94 across subjects; used as a dementia score, its prediction reaches AUROC 0.892 (age >= 60: 0.668),
matching or exceeding the dementia classifier (0.872; 0.643).

## 4. What I do not trust, and what would change my mind

* **Age-matched numbers rest on 166 subjects** (about 33 per test fold); the CIs are wide and the size of the
  age-independent signal could be anywhere from barely above chance to about 0.73 balanced accuracy.
* **Preprocessing is not mine.** The Kaggle slices are already cut, resized to a 2:1 frame and appear spatially
  normalised; I did not verify against the original volumes, and the anatomical level of each slice index is read by
  eye from one subject.
* **Two architectures, untuned.** ResNet-18 (and EfficientNet-B0, MIL) at 128 px with a fixed 8-epoch budget; the inner validation often picked
  epochs 1-3 on subject splits (fast overfitting). A better model might find more signal, but the leakage and age
  conclusions are shared by model-free pixel probes, which makes them robust to this.
* **The demographics come from a Kaggle mirror** of the OASIS cross-sectional table; I checked internal consistency
  (CDR vs folder label) but not every row against the official release.
* **Post-hoc choices:** the slice-band contrast and the rim width of the head mask were chosen after looking at data.
* **Crude masks.** The "brain only" region is a thresholded and eroded head mask, not a skull-strip (low slices keep
  orbits and face).
* **Label granularity:** binary CDR hides the very-mild/mild distinction; the 2 Moderate subjects make 4-class
  results meaningless.

## 5. Next steps

3D or multi-slice models per subject (attention pooling over slices) evaluated on subject splits; a proper
skull-strip for the masking experiments; age-regressed or age-matched training with more seeds; external validation
on another cohort (e.g. ADNI) to test whether the age-independent signal transfers.

## Note on AI use

Code, analysis drafts and this text were produced with an AI assistant (Claude); every number was produced by the
scripts in the repository and checked by me. `AI_LOG.md` records the real cases where the AI's output was wrong and
how each was caught, e.g. an augmentation that mirrored the front and back of the head (caught by looking at the
images) and a `.gitignore` rule that would have dropped the data parser from the repository.

## References

Marcus et al., 2007, J. Cognitive Neuroscience (OASIS-1). Yagis et al., 2021, Scientific Reports (data leakage in 2D
CNN brain MRI classification). Wen et al., 2020, Medical Image Analysis (reproducible evaluation of CNNs for AD
classification). Kaggle datasets ninadaithal/imagesoasis and jboysen/mri-and-alzheimers. PyTorch, scikit-learn,
pytorch-grad-cam. (References to be checked against the papers before submission.)
