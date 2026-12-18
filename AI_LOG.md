# AI-use log

Real events only: what the AI produced -> what was wrong -> how it was caught -> the fix.
The AI assistant used for code and setup was Claude (Anthropic), via the Claude desktop app.

## 2026-12-12 - Wrong flip axis in the training augmentation
- **Produced:** `src/train.py` augmentation "random horizontal flip" (`x.flip(-1)`), written before any image had been looked at, on the assumption that the image width is the left-right axis of the head.
- **What was wrong:** the slices are 496 x 248 axial images in which the head lies sideways: anterior-posterior runs along the width, left-right along the height. A width flip swaps the front and back of the brain, which is not an anatomically plausible augmentation (a left-right mirror is).
- **How it was caught:** the data audit measured size 496 x 248, which prompted viewing a sample (`Mild Dementia/OAS1_0028_MR1_mpr-1_130.jpg`): frontal lobe on the right, occipital on the left, hemispheres split by a horizontal midline. Caught before any training run.
- **Fix:** flip the height axis instead (`x.flip(-2)`), with a comment explaining the orientation.

## 2026-12-12 - Baseline crashed on small data (fixed PCA size)
- **Produced:** `scripts/baselines.py` logistic-regression probe with `PCA(n_components=256)` hard-coded.
- **What was wrong:** PCA cannot have more components than training samples; on the 20-subject smoke subset (100 training images per fold) it raised `ValueError: n_components=256 must be between 0 and min(n_samples, n_features)=100`.
- **How it was caught:** the Step 5 smoke test of the baselines script crashed on its first logistic-regression fold.
- **Fix:** `n_components = min(256, n_train - 1, n_features)`. The full-data runs (about 69k training images) are unaffected.

## 2026-12-12 - .gitignore would have left the parser out of the repo
- **Produced:** `.gitignore` with the pattern `data/` to exclude the dataset folder.
- **What was wrong:** an unanchored `data/` matches a `data` directory at any depth, so it also ignored `src/data/` (the filename parser). The pushed repo would not have run.
- **How it was caught:** reviewing `git status` before the first commit; `src/data/parse.py` was missing from the staged files.
- **Fix:** anchored the pattern to the repo root (`/data/`) and re-staged; checked `src/data/` is now tracked.

## 2026-12-16 - Attribution region shares did not add up (all-zero Grad-CAM maps)
- **Produced:** `scripts/attribution.py` computing, per slice, the share of attribution in background / head rim / inner head as `region_sum / (total + 1e-12)`, then averaging per slice bin.
- **What was wrong:** Grad-CAM returns an all-zero map when a slice has no positive evidence for the target class. Those slices got shares of 0 / 0 / 0, which dragged the bin means down: in the smoke test the three Grad-CAM shares summed to 0.59-0.90 instead of 1.
- **How it was caught:** checking that the shares in the smoke-test table sum to 1 per row.
- **Fix:** all-zero maps get undefined (NaN) shares and are excluded from the means; the script prints how many slices were excluded. Rows now sum to 1.

## 2026-12-19 - MIL attention weights normalised over the wrong group (3x too large)
- **Produced:** `scripts/mil_summary.py` computing a "relative attention" per slice as attention x (number of slices in the scan), so that 1.0 means uniform weight. The slice count came from `groupby("scan_id").transform("size")` on the attention tables of all three seeds concatenated.
- **What was wrong:** each scan appears once per seed, so the group size was 183 instead of 61 and every relative weight was three times too large (band means 2.2-3.4 where they must average 1).
- **How it was caught:** the band means could not all be above 1 if the weights per scan sum to 1; checked by reading the first summary table.
- **Fix:** group by (seed, scan_id). Band means now range 0.74-1.13 around 1.
