# OASIS-1 Alzheimer's MRI: leakage and evaluation audit

How much does the way we split and score 2D MRI slices inflate reported accuracy, and what is left once age is
taken into account? Measured on the Kaggle "OASIS Alzheimer's Detection" slices (preprocessed axial slices from
OASIS-1). Write-up: [`report/writeup.md`](report/writeup.md). Everything in one document: [`report/PROJECT_DOCUMENT.md`](report/PROJECT_DOCUMENT.md). Research record: [`WORK_LOG.md`](WORK_LOG.md).

## Main results (binary CDR 0 vs >= 0.5, ResNet-18, 5-fold CV, 3 seeds, 95% CIs by bootstrap over subjects)

| split | subject bal. acc | subject AUROC | inflation vs subject split |
|---|---|---|---|
| random image | 1.000 | 1.000 | +0.223 [+0.165, +0.289] |
| scan level (repeat scans separated) | 0.994 | 1.000 | +0.217 [+0.155, +0.275] |
| subject level | 0.777 [0.709, 0.835] | 0.872 [0.821, 0.912] | reference |
| subject level, age >= 60 | 0.622 [0.524, 0.730] | 0.643 [0.534, 0.759] | |

* Raw-pixel 5-NN: 1.000 (random), 0.994 (scan level), 0.558 (subject level); the nearest training slice is the same
  person for 100% / 98.8% / 0% of test slices. Repeat acquisitions are near-duplicates.
* Age alone: 0.820 balanced accuracy (all subjects), chance at age >= 60.
* Slice position: flat within uncertainty; basal-ganglia band best, skull-base band worst (exploratory).
* Shortcuts: no border or head-position shortcut; brain-only input = full image; skull-only input at chance at
  age >= 60; a 32-bin intensity histogram matches the CNN (AUROC 0.880), as does nWBV (0.904).
* Beyond: stacking the CNN score onto age + nWBV adds nothing (AUROC gain -0.009 to +0.005, all CIs include 0);
  attention-MIL (0.856) and EfficientNet-B0 (0.865) tie with ResNet-18 (0.872).
* Shuffled labels: random split still 1.000, subject split 0.51-0.54. Leakage dose: 1 / 3 / 10 / 61 leaked images per
  test subject raise AUROC 0.872 -> 0.902 / 0.917 / 0.953 / 0.979. A CNN trained only to regress nWBV classifies as well
  (AUROC 0.89). Brain-age gap: weak (+2 years at >= 60, adds nothing). Score ICC 0.98 across repeat scans.

## Dataset facts (measured by `scripts/audit_data.py`, full table in `results/data_audit.md`)
86,437 images, 347 subjects, 1,417 scans, 61 slices per scan (indices 100-160), 496 x 248 px.
Subjects per class: Non Demented 266, Very mild 58, Mild 21, Moderate 2. Median age 43.5 (non-demented) vs 77-78.

## Reproduce (Windows, PowerShell, NVIDIA GPU; run from the repo root)

Setup:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Data (Kaggle API token in `%USERPROFILE%\.kaggle\access_token`, never committed):

```powershell
.\.venv\Scripts\kaggle.exe datasets download ninadaithal/imagesoasis -p data\download
.\.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('data/download/imagesoasis.zip').extractall('data/raw')"
.\.venv\Scripts\kaggle.exe datasets download jboysen/mri-and-alzheimers -f oasis_cross-sectional.csv -p data\demographics
.\.venv\Scripts\python.exe scripts\audit_data.py
.\.venv\Scripts\python.exe scripts\cache.py --sizes 128 224
.\.venv\Scripts\python.exe scripts\masks.py
.\.venv\Scripts\python.exe -m src.splits --task binary --seeds 0 1 2
.\.venv\Scripts\python.exe -m pytest -q
```

Task 1 (about 4 h of GPU for all seeds; re-running a sweep skips finished configs):

```powershell
.\.venv\Scripts\python.exe scripts\baselines.py --task binary --seeds 0
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/resnet18_*_binary_s*.yaml"
foreach ($s in 0,1,2) { .\.venv\Scripts\python.exe scripts\inflation.py --runs results/resnet18_random_image_binary_s$s results/resnet18_scan_level_binary_s$s results/resnet18_subject_level_binary_s$s results/resnet18_subject_level_age60_binary_s$s --reference results/resnet18_subject_level_binary_s$s --seed $s --out results/inflation_resnet18_binary_s$s.md }
.\.venv\Scripts\python.exe scripts\seed_summary.py --seeds 0 1 2
foreach ($s in 0,1,2) { .\.venv\Scripts\python.exe scripts\age_checks.py --run results/resnet18_subject_level_binary_s$s --seed $s --out results/age_confound_checks_s$s.json }
```

(The seed-0 age check in the repo is `results/age_confound_checks.json`, written with the default `--out`.)

Task 2:

```powershell
.\.venv\Scripts\python.exe scripts\slice_position.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 --tag subject_level_seeds
.\.venv\Scripts\python.exe scripts\slice_position.py --runs results/resnet18_subject_level_age60_binary_s0 results/resnet18_subject_level_age60_binary_s1 results/resnet18_subject_level_age60_binary_s2 --tag age60_seeds
.\.venv\Scripts\python.exe scripts\slice_position.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 --min-age 60 --tag fullmodel_on_age60_seeds
.\.venv\Scripts\python.exe scripts\bin_contrast.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 --a 120 129 --b 100 109
.\.venv\Scripts\python.exe scripts\sweep.py configs\attr_resnet18_subject_level_binary_s0.yaml configs\attr_resnet18_subject_level_age60_binary_s0.yaml
.\.venv\Scripts\python.exe scripts\attribution.py --run results\resnet18_subject_level_binary_s0_ckpt --tag subject_level_s0
.\.venv\Scripts\python.exe scripts\attribution.py --run results\resnet18_subject_level_age60_binary_s0_ckpt --tag age60_s0
```

Task 3:

```powershell
.\.venv\Scripts\python.exe scripts\shortcuts.py --seeds 0 1 2
.\.venv\Scripts\python.exe scripts\tabular_checks.py --seeds 0 1 2
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/mask_*.yaml"
```

Beyond the three tasks (CNN vs age + brain volume, attention-MIL, second backbone):

```powershell
foreach ($s in 0,1,2) { .\.venv\Scripts\python.exe -m src.mil configs\mil_subject_level_binary_s$s.yaml; .\.venv\Scripts\python.exe -m src.mil configs\mil_subject_level_age60_binary_s$s.yaml }
.\.venv\Scripts\python.exe scripts\mil_summary.py
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/effb0_*.yaml"
.\.venv\Scripts\python.exe scripts\incremental_value.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 --tag full_cohort
.\.venv\Scripts\python.exe scripts\incremental_value.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 --min-age 60 --tag fullmodel_on_age60
.\.venv\Scripts\python.exe scripts\incremental_value.py --runs results/resnet18_subject_level_age60_binary_s0 results/resnet18_subject_level_age60_binary_s1 results/resnet18_subject_level_age60_binary_s2 --tag age60_models
.\.venv\Scripts\python.exe scripts\incremental_value.py --runs results/effb0_subject_level_binary_s0 results/effb0_subject_level_binary_s1 results/effb0_subject_level_binary_s2 --tag effb0_full_cohort --n-perm 500
```

Follow-ups (what the CNN learned, leakage dose, brain age, learning curve, summary figure):

```powershell
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/shuffled_*.yaml"
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/resnet18_*_4class_*.yaml"
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/leak*.yaml"
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/lc*.yaml"
foreach ($s in 0,1,2) { .\.venv\Scripts\python.exe scripts\regress_target.py --seed $s --epochs 6; .\.venv\Scripts\python.exe scripts\regress_target.py --target age --healthy-only --seed $s --epochs 8 }
.\.venv\Scripts\python.exe scripts\regress_target.py --split subject_level_age60 --seed 0 --epochs 6
.\.venv\Scripts\python.exe scripts\brainage_summary.py --seeds 0 1 2
.\.venv\Scripts\python.exe scripts\score_correlates.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 results/resnet18_subject_level_age60_binary_s0
.\.venv\Scripts\python.exe scripts\reliability.py --runs results/resnet18_subject_level_binary_s0 results/resnet18_subject_level_binary_s1 results/resnet18_subject_level_binary_s2 results/resnet18_subject_level_age60_binary_s0 results/effb0_subject_level_binary_s0 results/mil_subject_level_binary_s0
.\.venv\Scripts\python.exe scripts\summary_figure.py
```

Smoke test (about 1 minute): `.\.venv\Scripts\python.exe scripts\sweep.py configs\smoke_random_image.yaml configs\smoke_subject_level.yaml`

Any run can be re-scored from its predictions: `.\.venv\Scripts\python.exe -m src.evaluate results\<run>`.
Prediction files are stored gzipped (`predictions.csv.gz`); the scripts read either form.

## Layout
| path | what |
|---|---|
| `src/data/parse.py` | filename parser (fails loudly), class and task label maps |
| `src/splits.py` | 5-fold StratifiedGroupKFold for random_image, scan_level, subject_level, subject_level_age60 |
| `src/train.py` | config-driven ResNet-18 CV training (AMP, fixed seeds, inner-validation epoch selection, optional input masks) |
| `src/mil.py` | attention-MIL over the slices of a scan |
| `src/evaluate.py` | slice and subject metrics, majority baseline, subject-bootstrap 95% CIs |
| `scripts/` | audit, cache, masks, baselines, sweep, inflation, seed summary, age and table checks, slice position, attribution, shortcuts |
| `configs/` | one YAML per run |
| `results/` | per run: config.yaml, predictions.csv.gz, metrics.json, plots; summary tables (`*.md`) |
| `report/writeup.md` | 2-3 page write-up |
| `NOTES.md`, `WORK_LOG.md`, `AI_LOG.md` | lab notebook, research record, AI-use log |

## References
- Kaggle dataset: N. Aithal, "OASIS Alzheimer's Detection", https://www.kaggle.com/datasets/ninadaithal/imagesoasis
- OASIS-1: Marcus et al., 2007, Journal of Cognitive Neuroscience.
- Demographics table mirror: https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers (`oasis_cross-sectional.csv`).
- Leakage in 2D CNN brain MRI: Yagis et al., 2021, Scientific Reports; Wen et al., 2020, Medical Image Analysis.
  (To be checked against the papers before submission.)
- Libraries: PyTorch/torchvision, scikit-learn, pytorch-grad-cam (Gildenblat et al.).
