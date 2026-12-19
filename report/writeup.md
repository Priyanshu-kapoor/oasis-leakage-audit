# Perfect scores, wrong reasons: a leakage and confound audit of the Kaggle OASIS Alzheimer's MRI slices

Priyanshu Kapoor · submission draft, 19 December 2026 · code, configs and every number:
https://github.com/Priyanshu-kapoor/oasis-leakage-audit

**Summary.** A ResNet-18 scores 1.000 on the Kaggle OASIS slices when images are split at random, and 0.777 balanced
accuracy (AUROC 0.872) when whole people are held out: an inflation of +0.22 [95% CI +0.17, +0.29]. The random split
scores 1.000 even with meaningless shuffled labels, so it measures recognition of the person, not disease. The honest
number is itself mostly age and brain shrinkage: age alone scores 0.82; among people aged 60 or more the CNN falls to
0.62; and the CNN adds nothing measurable to age plus one brain-volume number (nWBV) from the OASIS table.

## 1. Data, measured first

The Kaggle dataset holds 86,437 axial slices from OASIS-1. A parser and audit script (`results/data_audit.md`) found
347 subjects and 1,417 scans: every scan contributes exactly 61 slices (indices 100-160, inferior to superior), most
subjects have 3-4 repeat acquisitions (`mpr-N`) of one session, and 19 have a second session days to weeks later.
Subjects per class: Non Demented 266, Very mild 58, Mild 21, Moderate 2. With two Moderate subjects no per-class claim is
possible, so the main task is binary, CDR 0 vs CDR >= 0.5 (266 vs 81 subjects). Joining the OASIS-1 demographics
table (347/347 matched; its CDR agrees with the folder label for all 200 subjects that have one) revealed the main
confound: median age 43.5 for non-demented vs 78 for demented subjects (youngest 62). Restricting to age >= 60 gives a nearly
balanced cohort of 85 vs 81.

## 2. Methods

**Splits** (5-fold, stratified by label; only the grouping changes): *random image*; *scan level* (a scan's slices stay
together, but a person's repeat scans may not); *subject level* (`StratifiedGroupKFold` by subject); *subject level,
age >= 60*. **Models:** raw-pixel 5-nearest-neighbour and logistic-regression probes, which cannot learn anatomy; and
ResNet-18 (ImageNet weights, one-channel stem, 128 px, 8 epochs, class-weighted loss, flip and shift augmentation),
with the epoch chosen on an inner validation split grouped like the outer one, so test folds never influence training.
**Scoring:** slice level, and subject level by averaging slice probabilities (majority vote and top-20% mean as checks);
balanced accuracy, macro-F1, AUROC and confusion matrices beside the majority baseline (0.5). 95% CIs by bootstrap over
subjects, never slices; inflation as a paired difference on the same resampled subjects. Every CNN result is repeated
with 3 seeds (seed changes folds and initialisation) and reported as mean ± sd.

## 3. Results

### 3.1 Leakage (Task 1)

| split (ResNet-18, 3 seeds) | slice bal. acc | subject bal. acc | subject AUROC | inflation vs subject split |
|---|---|---|---|---|
| random image | 1.000 | 1.000 | 1.000 | +0.223 ± 0.010 [+0.165, +0.289] |
| scan level | 0.984 | 0.994 | 1.000 | +0.217 ± 0.008 [+0.155, +0.275] |
| **subject level** | 0.745 | **0.777 ± 0.010** | **0.872 ± 0.006** | reference |
| subject level, age >= 60 | 0.580 | 0.622 ± 0.030 | 0.643 ± 0.026 | |

* **The split, not the model, makes the perfect score.** The pixel k-NN shows the mechanism without deep learning:
  subject balanced accuracy 1.000 / 0.994 / 0.558 on random / scan / subject splits, and its nearest training image
  is the same person for 100% / 98.8% / 0% of test slices.
* **Holding out scans is not enough.** Repeat acquisitions are near-duplicates: the same slice of another `mpr` is
  as close in pixel space as the neighbouring slice of the same scan (median distance 1.06 vs 1.30; other people 6.79).
* **Perfect on meaningless labels.** With labels shuffled across subjects (each person keeps one random label), the
  random split still scores 1.000 (2 seeds) while the subject split gives 0.51-0.54. A random-split score cannot be
  read as disease detection.
* **Leakage acts like a dose.** Moving 1, 3, 10 or 61 random slices of each test person into training raises subject
  AUROC from 0.872 to 0.902, 0.917, 0.953 and 0.979 (3 seeds; Figure 1a). The last step to 1.0 needs the *same position* of the *same person*,
  which a repeat scan provides.
* **The usual 4-class number.** In the 4-class form often reported for this dataset, the random split gives 0.999
  slice accuracy; the subject split gives 0.69-0.72 accuracy but 0.39-0.47 balanced accuracy, and neither Moderate
  subject is recognised.
* Slice-level vs subject-level scoring changes little (0.745 vs 0.777): here the inflation comes from the split.

![Figure 1](../results/summary_figure.png)

*Figure 1. (a) Subject AUROC as test subjects' images leak into training (mean ± sd, 3 seeds). (b) Subject AUROC of
simple predictors and CNN variants on all subjects vs the age-matched cohort (subject splits, 3 seeds).*

### 3.2 The age confound

Age alone (logistic regression, same folds) reaches subject balanced accuracy 0.820 [0.777, 0.860], above the CNN.
At age >= 60 age is at chance and the CNN reaches 0.62 (trained on that cohort) to 0.65 (full-cohort models scored on
it). An image signal beyond age exists, but it is modest and its CIs reach down to about 0.52.

### 3.3 Slice position (Task 2)

Scoring subjects from one 10-slice band at a time gives a flat curve (AUROC 0.81-0.86 per band, all slices 0.87). In
every seed and cohort the basal-ganglia/third-ventricle band (120-129) was best and the skull-base band (100-109)
worst, by +0.04 to +0.10 AUROC (paired CI excluding 0 in 5 of 9 comparisons); the bands were picked after seeing the
first seed, so this is exploratory. An attention-MIL model that learns its own weighting of the 61 slices (Ilse et al.,
2018) ties with averaging (AUROC 0.856 ± 0.011) and learns nearly uniform weights, lowest at the skull base.
Integrated-gradients maps outline the ventricles in upper bands and also the posterior skull; they are descriptive.

### 3.4 Shortcuts and masking (Task 3)

| input (subject split, subject AUROC, 3 seeds) | all subjects | age >= 60 |
|---|---|---|
| 4 px image border (mostly background) | 0.66 | 0.60 (CI includes 0.5) |
| head position and size (mask area, centroid, box) | 0.63 | 0.55 (CI includes 0.5) |
| 32-bin intensity histogram (no spatial information) | **0.880** | **0.690** |
| nWBV, one brain-volume number from the OASIS table | 0.904 | 0.705 |
| ResNet-18, full image | 0.872 | 0.643 |
| ResNet-18, brain region only (scalp, skull, background zeroed) | 0.877 ± 0.011 | 0.673 ± 0.012 |
| ResNet-18, scalp/skull ring only | 0.720 ± 0.009 | 0.497 ± 0.009 |

There is no border or head-position shortcut: the little they carry fades with age matching. The skull is not needed
and, at age >= 60, carries nothing. The surprise is that a brightness histogram, which only measures how much of the
slice is dark fluid versus tissue, matches the CNN.

### 3.5 What the CNN actually learned

The histogram result suggested that the CNN measures global atrophy. Five follow-ups test this:

1. **No added value.** Stacking the CNN score onto age + nWBV changes AUROC by -0.009 to +0.005 across 9 runs; every
   CI includes 0 (EfficientNet-B0: -0.001 to +0.002).
2. **A volume network classifies as well.** A ResNet-18 trained only to *regress nWBV* predicts it with r = 0.94; as a
   dementia score it reaches AUROC 0.89 (age >= 60: 0.67; trained on that cohort: 0.70), at least as good as the
   dementia classifier.
3. **The score fires in healthy ageing.** Among CDR 0 subjects alone, where there is nothing to detect, the dementia
   score correlates with nWBV (Spearman rho about -0.7) and age (+0.7).
4. **"Looking older" is not enough.** A brain-age CNN trained on healthy subjects predicts age well (r = 0.93), but
   after bias correction demented people >= 60 look only 1.5-2.5 years older (CI includes 0 in 2 of 3 seeds), and the
   gap adds nothing to age + nWBV.
5. **Robust, not noisy.** The score is a stable trait of the person (ICC 0.98 across repeat scans); a second backbone
   (EfficientNet-B0, AUROC 0.865 ± 0.013) and MIL land in the same place; a learning curve (0.82 / 0.83 / 0.87 with
   25 / 50 / 100% of training subjects) says more data would help, towards the 0.90 of the volume number.

**Conclusion.** On these preprocessed 2D slices, the CNN behaves as an estimator of global brain atrophy, which rises
with both age and dementia. Leakage explains the perfect scores; age explains most of the honest score; atrophy beyond
age explains the rest. These are consistency arguments about what information the CNN uses, not a mechanistic proof.

## 4. Limitations, and what would change my mind

* **Small age-matched cohort.** 166 subjects (~33 per test fold): CIs are wide, and the age-independent signal could
  be anywhere from barely above chance to ~0.73 balanced accuracy. More subjects (or ADNI) would settle it.
* **Preprocessing is not mine.** The slices are pre-cut, resized and apparently registered; I did not check them
  against the original volumes, and slice-to-anatomy mapping was read by eye from one subject.
* **nWBV is computed from the original 3D scans** by the OASIS pipeline, so "matches nWBV" means the 2D CNN does no better
  than a classical volumetric measure, not that images are uninformative.
* **Models untuned.** 128 px, fixed 8-epoch budget, inner validation often chose epochs 1-3. A much better model might
  find more, but the leakage and age conclusions also hold for model-free pixel probes.
* **Post-hoc choices.** The slice-band contrast and the 6 px rim of the head mask were chosen after looking at data; the
  "brain only" region is a thresholded head mask, not a skull-strip. Several follow-ups (shuffled labels, 4-class,
  dose-response) have 2-3 seeds; the nWBV network on the age-matched cohort has one.
* **Demographics come from a Kaggle mirror** of the OASIS table, checked for consistency, not row by row.
* **Binary labels** hide the very-mild/mild distinction; two Moderate subjects make 4-class results anecdotal.

## 5. Next steps

3D models on the original OASIS volumes with subject splits; training with age as an input or with age-matched
sampling; a proper skull-strip; external validation on another cohort to test whether the atrophy-beyond-age signal
transfers.

## Note on AI use

Code, analysis drafts and parts of this text were produced with an AI assistant (Claude). Every number comes from
scripts in the repository, run on my laptop. `AI_LOG.md` lists the real cases where the AI's output was wrong and how
each was caught, for example a flip augmentation that mirrored the front and back of the head (caught by viewing the
images), a `.gitignore` rule that would have dropped the data parser from the repository, and an attention summary
that normalised over three seeds at once (caught because the weights could not all be above average).

## References

Marcus et al. (2007), *J. Cognitive Neuroscience* (OASIS-1). Yagis et al. (2021), *Scientific Reports* (data leakage
in 2D CNN brain-MRI classification). Wen et al. (2020), *Medical Image Analysis* (reproducible evaluation of CNNs for
AD classification). Ilse, Tomczak & Welling (2018), *ICML* (attention-based deep MIL). Cole & Franke (2017), *Trends in
Neurosciences* (brain age). Smith et al. (2019), *NeuroImage* (brain-age bias correction). Kaggle datasets
ninadaithal/imagesoasis and jboysen/mri-and-alzheimers. PyTorch, scikit-learn, pytorch-grad-cam. *(To be checked
against the papers before submission.)*
