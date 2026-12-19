# NOTES (dated lab notebook)

## 2026-12-19 22:30 IST - ALL EXPERIMENTS FINISHED (final)
Last runs (dose-response seeds 1-2 for 3 and 61 images) done. Write-up rewritten with all results and Figure 1
(`results/summary_figure.png`); full project document `report/PROJECT_DOCUMENT.md` (appendices added at the end).

## 2026-12-19 03:30 IST - ALL PLANNED EXPERIMENTS FINISHED
MIL 6/6 and EfficientNet-B0 3/3 done and written up (WORK_LOG, write-up, README). Nothing queued. Remaining work is the
report (Priyanshu, evening of 19 Dec): rewrite in own voice, check references.

## 2026-12-19 01:10 IST - HOLD by request (resume only when told; 11:30 plan cancelled unless told)
Resumed for ~1 min and stopped again; nothing new finished. Still to run (delete any partial folder first):
mil_subject_level_binary_s2, mil_subject_level_age60_binary_s1, s2; effb0_subject_level_binary_s0, s1, s2.
Age >= 60 masking 3-seed summary is now in WORK_LOG and the write-up.

## 2026-12-18 22:57 IST - PAUSED again by request (resume only when told)
Finished since the first pause: age >= 60 masking s2 (inner, rim) -> masking now 3 seeds; MIL age60_s0 and subject_level s1.
- mask_inner_subject_level_age60_binary_s1: bacc 0.601 AUROC 0.660
- mask_inner_subject_level_age60_binary_s2: bacc 0.633 AUROC 0.683
- mask_rim_subject_level_age60_binary_s1: bacc 0.488 AUROC 0.497
- mask_rim_subject_level_age60_binary_s2: bacc 0.531 AUROC 0.506
- mil_subject_level_binary_s1: bacc 0.744 AUROC 0.844
- mil_subject_level_age60_binary_s0: bacc 0.646 AUROC 0.677
Cut off (delete partial folder, rerun): mil_subject_level_binary_s2, effb0_subject_level_binary_s0.
Not started: mil age60 s1, s2; effb0 s1, s2. WORK_LOG + write-up already have the incremental-value section; masking/MIL not yet written up; nothing committed today.

## 2026-12-18 17:10 IST - PAUSED by request (resume only when told). Checkpoint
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

## 2026-12-18 - Task 3 finished; write-up from now on
- All masking runs and shortcut probes had finished before the laptop went offline on 12-17; the GitHub sign-in in the
  Terminal panel worked and the push went through.
- Added `scripts/tabular_checks.py` (age / nWBV classifiers, CPU, seconds) to interpret the histogram result; no new
  GPU runs from today.
- Mask experiment budget: age >= 60 masking has one seed only (stated in the write-up).
- Write-up draft: `report/writeup.md`. README now carries the result tables and the full reproduce sequence.

### Methods in plain words (Task 3)
- **Shortcut probe:** a simple classifier sees only one crude property of the slice (its border pixels, its brightness
  histogram, where the head sits); if that alone predicts the label, a CNN could exploit it without learning anatomy.
- **Region masking:** retrain the CNN with everything outside one region set to black; if accuracy holds with the brain
  alone and collapses with the skull ring alone, the skull is not what the model needs.
- **nWBV:** normalised whole-brain volume from the OASIS table, the brain's share of intracranial volume; it falls with
  both age and dementia, so it is a one-number summary of atrophy.

## 2026-12-16 (evening) - Task 1 x 3 seeds and Task 2 done
- Seeds 1 and 2 finished (the laptop went offline after they ended; nothing was lost). Seed summary:
  `results/inflation_resnet18_binary_seeds.md` (`scripts/seed_summary.py`). Inflation +0.22 (sd 0.01).
- Task 2: `scripts/slice_position.py`, `scripts/bin_contrast.py`, `scripts/attribution.py`; results in WORK_LOG.
  The 120-129 vs 100-109 contrast was chosen after looking at the seed-0 curve: report it as exploratory.
- New config option `save_checkpoints` (weights in `results/<run>/checkpoints/`, git-ignored, about 45 MB per fold).
- Next (Task 3, only if it fits before 18 Dec): (a) border-only / intensity-histogram-only / head-mask-geometry-only
  classifiers on subject splits; (b) CNN on brain-only (rim and background zeroed) vs rim-only inputs, to test the
  posterior-rim pattern seen in the IG maps. (b) needs a skull-strip; the threshold+erosion mask is crude.
- From 18 Dec: write-up first. Draft outline from WORK_LOG.

### Methods in plain words (Task 2)
- **Per-bin evaluation:** the same trained model scores each subject using only the slices from one 10-slice band;
  comparing bands shows where in the brain the usable signal sits, without training new models.
- **Paired bin contrast:** for the same resampled subjects, AUROC from band A minus AUROC from band B; pairing removes
  the subject-sampling noise that both bands share.
- **Grad-CAM:** weights the last convolutional feature maps by how much each raises the class score; cheap but only
  as sharp as the 4 x 4 feature grid.
- **Integrated gradients:** adds up the gradient along a straight path from a black image to the real one, giving a
  per-pixel share of the score; sharp but depends on the baseline and on pixel brightness.

## 2026-12-16 - Task 1 seed 0 complete
- All 4 ResNet-18 runs finished; `results/inflation_resnet18_binary_s0.md` written; age checks in
  `results/age_confound_checks.json` (`scripts/age_checks.py`).
- Headline: random/scan splits inflate subject balanced accuracy by +0.22 [+0.17, +0.28]; age alone gets 0.82 on the
  full cohort; at age >= 60 the CNN gets 0.60-0.65.
- Next: seeds 1 and 2 for the 4 ResNet configs (~75 min each seed), then Task 2 (accuracy vs slice index from the
  existing predictions.csv: no new training needed for the first look).
- Decision: predictions.csv files are committed gzipped (`predictions.csv.gz`, pandas reads them directly); the plain
  CSVs are git-ignored to keep the repo small.

## 2026-12-15 (about 17:05 IST) - STOPPED again at the user's request
- Finished (metrics.json present): resnet18_random_image_binary_s0, resnet18_scan_level_binary_s0,
  resnet18_subject_level_age60_binary_s0.
- Interrupted: resnet18_subject_level_binary_s0 in fold 1 (restarts from fold 0, about 17 min). Inflation table not run.
- Resume command (one line, PowerShell, from the repo root):
  `.venv\Scripts\python.exe -u scripts\sweep.py --glob "configs/resnet18_*_binary_s0.yaml" *> results\log_sweep_task1_s0.txt; .venv\Scripts\python.exe -u scripts\inflation.py --runs results/resnet18_random_image_binary_s0 results/resnet18_scan_level_binary_s0 results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_age60_binary_s0 --reference results/resnet18_subject_level_binary_s0 --out results/inflation_resnet18_binary_s0.md`
- Seen: age >= 60 run chose epochs 6,1,1,5,3 on the inner validation (very early in two folds): the model overfits
  fast when subjects are held out; worth a note, not a fix.

## 2026-12-15 - Task 1 sweep resumed (about 16:05 IST)
- Running in the background: the 4 ResNet-18 configs, then `scripts/inflation.py` (log files `results/log_sweep_task1_s0.txt`,
  `results/log_inflation.txt`). If stopped again, the resume command below still applies (finished configs are skipped;
  a config stopped mid-way restarts from fold 0).
- Resolved the open question from 12-12: same-slice mpr repeats are as close as adjacent slices (median 1.06 vs 1.30,
  other subjects 6.79; 0/120 exact copies). See WORK_LOG 2026-12-15.

## 2026-12-12 (about 16:30 IST) - Task 1 runs STOPPED at the user's request

### Resume checkpoint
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

### Seen in the baselines (details in WORK_LOG.md)
- k-NN on raw 64 px pixels: subject-level balanced accuracy 1.000 on the random split, 0.994 on the scan-level split,
  0.558 on the subject split. The nearest training image belongs to the same subject for 100% / 98.8% / 0% of test images.
- Open question: the median nearest-neighbour distance is the same (0.87) for random and scan-level splits, although the
  scan-level split removes the adjacent slices of the same scan. Check whether the mpr repeats in this Kaggle export are
  near-identical copies (compare nn_dist distributions; look for exact duplicates across mpr-N). Don't claim either way yet.

## 2026-12-12 - Setup finished; ready for the first real runs

### State
- Environment: `.venv` (Python 3.11.9), torch 2.11.0+cu128, CUDA available on the RTX 4060 Laptop GPU.
- Data: `data/raw/Data/<class>/` (86,437 JPEGs, read-only), `data/demographics/oasis_cross-sectional.csv`,
  `data/index.csv`, `data/cache/{images_128.npy, images_224.npy, meta.csv}`.
- `pytest`: 21 passed on synthetic AND real metadata. Smoke runs for random_image and subject_level passed;
  `python -m src.evaluate results/smoke_*` reproduces the training-time metrics from predictions.csv.
- One full-data epoch (128 px, 55k training images) takes about 23 s.
- Setup was paused about two hours at the user's request (download stopped at 560 MB, resumed fine).

### Next (suggested order for tonight)
1. `python scripts/baselines.py --task binary --seeds 0` (raw-pixel k-NN + logistic regression on all 4 splits, minutes).
2. `python scripts/sweep.py --glob "configs/resnet18_*_binary_s0.yaml"` (4 configs, about 17 min each, ~70 min).
3. Then seeds 1 and 2 of the same configs (copy the yaml, change `seed` and `run_name`).

### Decisions (one line each, with the reason)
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

### Methods in plain words (for the interview)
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

### Open questions / things not to trust yet
- The 2:1 image frame and slice range 100-160 come from the dataset author's preprocessing; how they map to the
  original OASIS volumes is not verified.
- The demographics come from a Kaggle mirror of the OASIS table, not the official download; spot-check a few rows
  against oasis-brains.org before citing.
- The 19 subjects with two sessions are all Non Demented; they add near-duplicate pairs only to one class.
