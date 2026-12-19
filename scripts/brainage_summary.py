"""Brain-age gap analysis for the models from `regress_target.py --target age --healthy-only`.

The raw gap (predicted - true age) is biased: models shrink predictions towards the training mean, so old people get
negative gaps whatever their health ("regression to the mean"). Standard correction (e.g. Smith et al., 2019,
NeuroImage; Le et al., 2018, Frontiers in Psychiatry): fit predicted = a + b * age on HEALTHY subjects and use the
residual as the corrected gap. Here a, b are fitted on the healthy subjects of the other folds (out-of-fold), so a
subject's correction never uses that subject. Reported at age >= 60 (all demented subjects are >= 60):
mean corrected gap per class with a subject-bootstrap CI of the difference, AUROC of the gap alone, and AUROC of
logistic regressions age vs age + gap vs age + nWBV vs age + nWBV + gap on the same folds.

Usage:
    python scripts/brainage_summary.py --seeds 0 1 2      -> results/brainage_summary.md
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_auc(d: pd.DataFrame, cols: list[str]) -> float:
    """Out-of-fold AUROC of a logistic regression on cols, using the subjects' outer folds."""
    s = np.zeros(len(d))
    for k in sorted(d["fold"].unique()):
        tr, te = (d["fold"] != k).to_numpy(), (d["fold"] == k).to_numpy()
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(d.loc[tr, cols], d.loc[tr, "label"])
        s[te] = clf.predict_proba(d.loc[te, cols])[:, 1]
    return roc_auc_score(d["label"], s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path("results/brainage_summary.md"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    lines = ["# Brain age from healthy brains (CNN trained on CDR 0 subjects only)\n",
             "| seed | MAE healthy (years) | r healthy | corrected gap at >= 60: CDR 0 / CDR >= 0.5 | difference [95% CI] | "
             "AUROC gap | AUROC age | age+gap | age+nWBV | age+nWBV+gap |", "|---|---|---|---|---|---|---|---|---|---|"]
    for seed in args.seeds:
        run = Path(f"results/brainage_subject_level_s{seed}")
        d = pd.read_csv(run / "subjects.csv")
        fold = pd.read_csv(run / "predictions.csv").groupby("subject_id")["fold"].first()
        d = d.join(fold, on="subject_id")
        d["cgap"] = np.nan
        for k in sorted(d["fold"].unique()):
            h = d[(d["fold"] != k) & (d["label"] == 0)]
            b, a = np.polyfit(h["age"], h["pred"], 1)
            m = d["fold"] == k
            d.loc[m, "cgap"] = d.loc[m, "pred"] - (a + b * d.loc[m, "age"])
        h0 = d[d["label"] == 0]
        o = d[d["age"] >= 60].reset_index(drop=True)
        g0, g1 = o.loc[o.label == 0, "cgap"].to_numpy(), o.loc[o.label == 1, "cgap"].to_numpy()
        rng = np.random.default_rng(seed)
        boots = [rng.choice(g1, len(g1)).mean() - rng.choice(g0, len(g0)).mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"| {seed} | {(h0['pred'] - h0['age']).abs().mean():.1f} | {np.corrcoef(h0['pred'], h0['age'])[0, 1]:.3f} | "
                     f"{g0.mean():+.1f} / {g1.mean():+.1f} | {g1.mean() - g0.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                     f"{roc_auc_score(o['label'], o['cgap']):.3f} | {cv_auc(o, ['age']):.3f} | {cv_auc(o, ['age', 'cgap']):.3f} | "
                     f"{cv_auc(o, ['age', 'nwbv']):.3f} | {cv_auc(o, ['age', 'nwbv', 'cgap']):.3f} |")
        print(lines[-1])
    lines.append("\nGap in years (corrected, out-of-fold). AUROC columns: age >= 60 subjects, logistic regressions "
                 "cross-validated on the outer subject folds.")
    args.out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
