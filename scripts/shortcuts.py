"""Task 3: can non-anatomical or crude image properties alone predict the class? Subject splits only.

Feature sets (computed on the 128 px cache, where the 496 x 248 slice occupies rows 32-95 after square padding):
* border     - pixels of a 4 px frame around the original image area (corners and edges, mostly background);
* histogram  - 32-bin intensity histogram of non-zero pixels + mean and sd of the whole slice;
* mean       - mean intensity of the slice only (1 feature);
* geometry   - head mask area, centroid (row, col), bounding-box height and width, rim and inner areas
               (from data/cache/regions_128.npy; head position and size);
* slice      - slice index only (control: should be useless, every subject has every slice).
Each set: per-slice logistic regression (standardised, class-balanced) and a histogram gradient-boosting model,
trained on the training folds of the same subject-level folds as the CNN; scored like the CNN (subject = mean
probability, subject-bootstrap CIs).

Usage:
    python scripts/shortcuts.py --seeds 0 1 2 --splits subject_level subject_level_age60
Writes results/shortcuts/<features>_<model>_<split>_seed<k>/ (predictions.csv, metrics.json) and summary.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import evaluate_predictions  # noqa: E402
from src.splits import make_folds  # noqa: E402

ROWS = slice(32, 96)  # rows of the 128 px cache that hold the image (the rest is padding)


def build_features(cache: Path) -> dict[str, np.ndarray]:
    """All feature sets for every slice (row i = image_id i)."""
    X = np.load(cache / "images_128.npy", mmap_mode="r")
    R = np.load(cache / "regions_128.npy", mmap_mode="r")
    meta = pd.read_csv(cache / "meta.csv")
    n = len(X)
    border, hist, mean, geom = [], [], [], []
    rr, cc = np.mgrid[0:64, 0:128]
    frame = np.zeros((64, 128), bool)
    frame[:4], frame[-4:], frame[:, :4], frame[:, -4:] = True, True, True, True
    for i in range(0, n, 4096):
        x = np.asarray(X[i:i + 4096, ROWS]).astype(np.float32)
        r = np.asarray(R[i:i + 4096, ROWS])
        border.append(x[:, frame] / 255.0)
        h = np.stack([np.histogram(v[v > 0], bins=32, range=(1, 256))[0] for v in x]).astype(np.float32)
        h /= np.maximum(h.sum(1, keepdims=True), 1)
        m, s = x.mean((1, 2)) / 255.0, x.std((1, 2)) / 255.0
        hist.append(np.column_stack([h, m, s]))
        mean.append(m[:, None])
        head = r > 0
        area = head.sum((1, 2)).astype(np.float32)
        a = np.maximum(area, 1)
        cy = (head * rr).sum((1, 2)) / a
        cx = (head * cc).sum((1, 2)) / a
        rows_any, cols_any = head.any(2), head.any(1)
        hgt = rows_any.sum(1).astype(np.float32)
        wid = cols_any.sum(1).astype(np.float32)
        geom.append(np.column_stack([area, cy, cx, hgt, wid, (r == 1).sum((1, 2)), (r == 2).sum((1, 2))]))
    return {"border": np.concatenate(border), "histogram": np.concatenate(hist), "mean": np.concatenate(mean),
            "geometry": np.concatenate(geom), "slice": meta[["slice_index"]].to_numpy(np.float32)}


def model(name: str, seed: int):
    """Logistic regression (linear) or gradient boosting (non-linear), both class-balanced."""
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced", random_state=seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--splits", nargs="+", default=["subject_level", "subject_level_age60"])
    ap.add_argument("--features", nargs="+", default=["border", "histogram", "mean", "geometry", "slice"])
    ap.add_argument("--models", nargs="+", default=["logreg", "hgb"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results/shortcuts"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    meta = pd.read_csv(args.cache / "meta.csv")
    t0 = time.time()
    F = build_features(args.cache)
    print(f"features built in {time.time() - t0:.0f}s: " + ", ".join(f"{k} {v.shape[1]}" for k, v in F.items()))
    rows = []
    for split in args.splits:
        for seed in args.seeds:
            folds = make_folds(meta, split, "binary", 5, seed).merge(
                meta[["image_id", "session", "scan_id", "slice_index"]], on="image_id")
            for feat in args.features:
                for mname in args.models:
                    name = f"{feat}_{mname}_{split}_seed{seed}"
                    out = args.out / name
                    if (out / "metrics.json").exists():
                        res = json.loads((out / "metrics.json").read_text())
                    else:
                        out.mkdir(parents=True, exist_ok=True)
                        parts = []
                        for f in range(5):
                            tr, te = folds[folds["fold"] != f], folds[folds["fold"] == f]
                            clf = model(mname, seed).fit(F[feat][tr["image_id"].to_numpy()], tr["label"].to_numpy())
                            p = clf.predict_proba(F[feat][te["image_id"].to_numpy()])
                            d = te[["image_id", "subject_id", "session", "scan_id", "slice_index", "label", "fold"]].copy()
                            d["prob_0"], d["prob_1"] = p[:, 0], p[:, 1]
                            parts.append(d)
                        pred = pd.concat(parts, ignore_index=True)
                        pred.to_csv(out / "predictions.csv", index=False)
                        res = evaluate_predictions(pred, 2, n_boot=args.n_boot, seed=seed)
                        (out / "metrics.json").write_text(json.dumps(res, indent=2))
                    c = res["ci95_subject_bootstrap"]["subject_mean_prob"]
                    rows.append({"features": feat, "model": mname, "split": split, "seed": seed,
                                 "subject_bacc": res["subject_mean_prob"]["balanced_accuracy"],
                                 "subject_bacc_lo": c["balanced_accuracy"][0], "subject_bacc_hi": c["balanced_accuracy"][1],
                                 "subject_auroc": res["subject_mean_prob"]["auroc"],
                                 "subject_auroc_lo": c["auroc"][0], "subject_auroc_hi": c["auroc"][1],
                                 "slice_auroc": res["slice"]["auroc"]})
                    print(f"{name}: subject AUROC {rows[-1]['subject_auroc']:.3f} "
                          f"[{c['auroc'][0]:.3f}, {c['auroc'][1]:.3f}]  ({time.time() - t0:.0f}s)")
    s = pd.DataFrame(rows)
    s.to_csv(args.out / "summary.csv", index=False)
    g = s.groupby(["split", "features", "model"])
    t = g.agg(subject_auroc=("subject_auroc", "mean"), sd=("subject_auroc", "std"), lo=("subject_auroc_lo", "min"),
              hi=("subject_auroc_hi", "max"), bacc=("subject_bacc", "mean"), n=("seed", "nunique")).reset_index()
    lines = ["# Shortcut probes (subject-level splits)\n",
             "Subject AUROC: mean over seeds (sd) [envelope of per-seed 95% subject-bootstrap CIs]; subject bal. acc mean.\n",
             "| split | features | model | seeds | subject AUROC | subject bal. acc |", "|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        sd = "" if np.isnan(r["sd"]) else f" ({r['sd']:.3f})"
        lines.append(f"| {r['split']} | {r['features']} | {r['model']} | {r['n']} | {r['subject_auroc']:.3f}{sd} "
                     f"[{r['lo']:.3f}, {r['hi']:.3f}] | {r['bacc']:.3f} |")
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
