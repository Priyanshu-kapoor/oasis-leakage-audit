# OASIS-1 Alzheimer's MRI: leakage and evaluation audit

How much does the way we split and score 2D MRI slices inflate reported accuracy? This repo measures it on the
Kaggle "OASIS Alzheimer's Detection" dataset (preprocessed axial slices from OASIS-1), comparing random-image,
scan-level, subject-level and age-matched subject-level cross-validation, at slice and subject level.

Status (2026-12-12): pipeline built and smoke-tested; experiments start next. Results tables will be added here.

## Dataset facts (measured by `scripts/audit_data.py`, full table in `results/data_audit.md`)
86,437 images, 347 subjects, 1,417 scans, 61 slices per scan (indices 100-160), 496 x 248 px.
Subjects per class: Non Demented 266, Very mild 58, Mild 21, Moderate 2. Main task: binary CDR 0 vs CDR >= 0.5.

## Reproduce (Windows, PowerShell, NVIDIA GPU)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Kaggle API token: save it to `%USERPROFILE%\.kaggle\access_token` (never commit it). Then:

```powershell
.\.venv\Scripts\kaggle.exe datasets download ninadaithal/imagesoasis -p data\download
.\.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('data/download/imagesoasis.zip').extractall('data/raw')"
.\.venv\Scripts\kaggle.exe datasets download jboysen/mri-and-alzheimers -f oasis_cross-sectional.csv -p data\demographics
.\.venv\Scripts\python.exe scripts\audit_data.py          # -> data/index.csv, results/data_audit.md
.\.venv\Scripts\python.exe scripts\cache.py --sizes 128 224   # -> data/cache/*.npy, meta.csv
.\.venv\Scripts\python.exe -m pytest -q                   # split and evaluation invariants
```

Experiments:

```powershell
# subject->fold CSVs for every split type (results/splits/)
.\.venv\Scripts\python.exe -m src.splits --task binary --seeds 0 1 2
# raw-pixel memorisation probes (k-NN, logistic regression) on every split
.\.venv\Scripts\python.exe scripts\baselines.py --task binary --seeds 0
# CNN runs; re-running the same command resumes (finished configs are skipped)
.\.venv\Scripts\python.exe scripts\sweep.py --glob "configs/resnet18_*_binary_s0.yaml"
# re-score any run from its predictions.csv
.\.venv\Scripts\python.exe -m src.evaluate results\resnet18_subject_level_binary_s0
```

Smoke test (about 1 minute): `.\.venv\Scripts\python.exe scripts\sweep.py configs\smoke_random_image.yaml configs\smoke_subject_level.yaml`

## Layout
| path | what |
|---|---|
| `src/data/parse.py` | filename parser (fails loudly), class and task label maps |
| `src/splits.py` | 5-fold StratifiedGroupKFold for random_image, scan_level, subject_level, subject_level_age60 |
| `src/train.py` | config-driven ResNet-18 CV training (AMP, fixed seeds, inner-validation epoch selection) |
| `src/evaluate.py` | slice and subject metrics, majority baseline, subject-bootstrap 95% CIs |
| `scripts/` | audit, cache, baselines, sweep |
| `configs/` | one YAML per run |
| `results/<run>/` | config.yaml, folds.csv, predictions.csv, metrics.json, plots |
| `NOTES.md`, `WORK_LOG.md`, `AI_LOG.md` | lab notebook, research record, AI-use log |

## Every run writes
`config.yaml`, `folds.csv` (image -> fold), `predictions.csv` (one row per test image: subject, scan, slice, label,
class probabilities, fold), `metrics.json` (slice, subject mean-probability / majority / top-k metrics, majority-class
baseline, per-fold values, subject-bootstrap CIs), `curves.png`, `confusion_*.png`.

## References
- Kaggle dataset: N. Aithal, "OASIS Alzheimer's Detection", https://www.kaggle.com/datasets/ninadaithal/imagesoasis
- OASIS-1: Marcus et al., 2007, Journal of Cognitive Neuroscience (open access series of imaging studies).
- Demographics table mirror: https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers (`oasis_cross-sectional.csv`).
- Leakage in 2D CNN brain MRI: Yagis et al., 2021, Scientific Reports; Wen et al., 2020, Medical Image Analysis.
  (To be checked against the papers before the write-up.)
- Libraries: PyTorch/torchvision, scikit-learn, pytorch-grad-cam (Gildenblat et al.).
