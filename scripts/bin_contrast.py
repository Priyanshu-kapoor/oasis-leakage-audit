"""Paired subject-bootstrap test of the difference in subject AUROC between two slice bins of the same run.

Each subject is scored once from its slices in bin A and once from its slices in bin B (mean probability); the
same resampled subjects are used for both, so the CI reflects only the bin effect.

Usage:
    python scripts/bin_contrast.py --runs results/resnet18_subject_level_binary_s0 ... --a 120 129 --b 100 109 [--min-age 60]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import read_predictions  # noqa: E402


def subject_scores(df: pd.DataFrame, lo: int, hi: int) -> pd.Series:
    """Mean P(CDR >= 0.5) per subject over slices lo..hi."""
    d = df[(df["slice_index"] >= lo) & (df["slice_index"] <= hi)]
    return d.groupby("subject_id")["prob_1"].mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--a", type=int, nargs=2, required=True)
    ap.add_argument("--b", type=int, nargs=2, required=True)
    ap.add_argument("--min-age", type=float, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    args = ap.parse_args()
    age = pd.read_csv(args.meta).groupby("subject_id")["age"].first()
    for k, run in enumerate(args.runs):
        df = read_predictions(run)
        if args.min_age is not None:
            df = df[df["subject_id"].map(age) >= args.min_age]
        y = df.groupby("subject_id")["label"].first()
        sa, sb = subject_scores(df, *args.a).loc[y.index], subject_scores(df, *args.b).loc[y.index]
        est = roc_auc_score(y, sa) - roc_auc_score(y, sb)
        rng = np.random.default_rng(k)
        diffs = []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(y), len(y))
            if y.iloc[i].nunique() < 2:
                continue
            diffs.append(roc_auc_score(y.iloc[i], sa.iloc[i]) - roc_auc_score(y.iloc[i], sb.iloc[i]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = 2 * min(np.mean(np.array(diffs) <= 0), np.mean(np.array(diffs) >= 0))
        print(f"{run.name}{' (age>=%g)' % args.min_age if args.min_age else ''}: AUROC bin {args.a} - bin {args.b} = "
              f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}], bootstrap two-sided p ~ {p:.3f}, n={len(y)}")


if __name__ == "__main__":
    main()
