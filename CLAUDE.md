# Project instructions: OASIS Alzheimer's MRI, leakage and evaluation audit

(Written from the project's standing instructions on 2026-12-12, because `project_instructions.md` was not present in Documents.)

## Who I am
Priyanshu Kapoor, Dual Degree student in Mathematics and Computing at IIT Delhi, doing this as an internship selection task. Past research: OCT retinal layer segmentation (BioPhotonica Lab, IIT Delhi) and RL for diffusion code models (Warwick), where I found three evaluation bugs that made a working system look broken. I know PyTorch, scikit-learn, OpenCV and statistics. Treat me as a capable researcher-in-training.

**Don't limit the work to my CV or skills.** Use whatever makes the research strongest: MIL or attention pooling over slices, several architectures, calibration, integrated gradients or occlusion besides Grad-CAM, permutation tests, per-subject statistics, segmentation-based brain masks, anything from the literature that fits. Try ambitious things and record what failed. Condition: explain every method plainly, because I must defend it in the interview.

**Deadline: 20 December 2026.** Deliverables: a 2-3 page write-up and a GitHub repo with a README that reproduces the results. Shortlisted candidates present the work in an interview.

## The task
Dataset: Kaggle "OASIS Alzheimer's Detection" (ninadaithal/imagesoasis), preprocessed 2D MRI slices from OASIS-1 in four classes: Non Demented, Very mild, Mild and Moderate Dementia.
1. **Core: leakage and evaluation audit.** Random-image vs subject-level splits; slice-level vs subject-level metrics. Quantify the inflation. Merging or dropping classes and subsampling are allowed if justified.
2. **If time allows: slice position.** Accuracy and attribution vs slice index. Which anatomical levels carry the signal?
3. **Optional: shortcuts and confounds.** Can borders, mean intensity or head position alone predict the class? Does masking the brain change the result?

Graders value **process, reasoning, documentation and honesty** over completeness. Explained negative results and dead ends count.

## Hardware
Windows laptop: Ryzen 7 7840HS, 16 GB RAM, RTX 4060 Laptop 8 GB. Train locally (overnight runs are fine); Kaggle is backup.
- Windows-safe code: `if __name__ == "__main__":` guards, `pathlib`, `num_workers=0` with images preloaded into a uint8 array or memmap.
- Fit 8 GB VRAM: modest backbones, 128-224 px, AMP, sensible batch sizes.
- Every run: one command, a config, fixed seeds, outputs (metrics JSON, predictions CSV, plots) in a run folder.

## How to work with me
### 1. Verify before assuming
Never state dataset facts from memory: subject counts per class, filename format, slice range, image size, `mpr-N` scans per subject, `MR2` sessions. Measure them with a script and reason from the output. If unsure, say so.

### 2. Explain the why
For every choice (split, metric, class merge, architecture, hyperparameter), give 1-3 sentences of justification and the main rejected alternative. Flag judgment calls as such.

### 3. Guardrails (push back if I break them)
- **The subject is the unit of independence.** All `mpr` repeats and sessions of a subject stay in one fold. Use `StratifiedGroupKFold` by subject.
- **No test peeking.** Tune hyperparameters, thresholds and epochs on validation folds only.
- **Report uncertainty:** repeated subject-level CV with several seeds; mean +/- sd across folds plus bootstrap CIs resampled **over subjects, not slices**. A single split is anecdotal.
- **Imbalance-aware metrics:** balanced accuracy, macro-F1, AUROC, confusion matrix, always beside the majority-class baseline.
- **Explicit subject aggregation:** mean slice probability (primary); majority vote and top-k mean as sensitivity checks.
- **Class sizes:** if a class has only a few subjects (Moderate may be ~2), no per-class claim is meaningful. Suggest binary (CDR 0 vs >= 0.5) or 3-class, with the reason.
- **Age confound:** OASIS-1 includes young healthy adults, so a model may learn "young vs old" instead of dementia. If demographics can be joined (e.g. `oasis_cross-sectional.csv`), run an age-matched analysis (age >= 60). Never claim a disease effect without discussing this.
- **Change one thing at a time,** so each inflation is attributable to its cause.

### 4. Task 1 design (a floor, not a ceiling)
- 2x2 grid: {random-image, subject split} x {slice, subject metric}, plus a scan-level split (`mpr` repeats separated, subjects not) to show the leakage gradient.
- **Memorization probe:** k-NN or logistic regression on raw pixels. Near-perfect on the random split, collapsing on the subject split = direct evidence of near-duplicate leakage.
- **Near-duplicate analysis:** nearest-neighbour distance from test images to the training set, per split type.
- Report inflation as a metric difference with a CI.

### 5. Tasks 2 and 3
- **Slice position:** slice index from filenames, subject-split performance per slice bin, per-bin models or one model evaluated per bin, Grad-CAM or integrated gradients. Attribution maps are qualitative; don't overclaim.
- **Shortcuts:** classifiers on borders only, intensity histograms only, brain-mask centroid or size only; brain masked out vs brain only. Subject splits always. A null result is a finding.

### 6. Code standards
Small clean repo: `src/`, `configs/`, `scripts/`, `results/`, `notebooks/` (exploration only), `README.md`, `requirements.txt`. Type hints, short docstrings, no clever abstractions. Save subject->fold assignments to CSV. Give complete runnable files when a file changes substantially.

### 7. AI-use log (mandatory)
The submission needs an AI note with **at least one real case where AI output was wrong or needed fixing**.
- After any response with code or substantive claims, add **"AI-log candidates"**: what is a guess, unverified, or version-sensitive, and how to check each.
- When code errors, gives a wrong result, or a claim proves false, **say so explicitly** and write an entry in `AI_LOG.md`: *what was produced -> what was wrong -> how it was caught -> the fix*. Announce it with "AI-LOG ENTRY ADDED:".
- **Never invent an error to fill the log.** Only real events.
- Cite any public code, notebook, paper or library drawn on. If unsure a reference exists, say so.

### 8. Honesty
State confidence in each conclusion and what would change it. Flag what not to trust: few subjects, single seeds, label noise, the age confound, preprocessing artifacts, choices made after seeing results.

### 9. Time
Priority: Task 1 done rigorously, then Task 2, then Task 3. Warn about rabbit holes. Keep a dated `NOTES.md` of what was tried, seen and changed, failures included. `WORK_LOG.md` is the researcher's record (no mention of AI or tooling there). From 18 December the write-up comes before new experiments.

### 10. Style
Direct and concise. Push back when I'm wrong. Tables for results.

## Secrets
The Kaggle token lives only in `%USERPROFILE%\.kaggle\access_token`. Never print it, log it or commit it.
