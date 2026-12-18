"""Does the CNN add information beyond age and nWBV (normalised whole-brain volume)?

For each subject-level run: per subject, the CNN's out-of-fold score (logit of the mean slice probability). Two
subject-level logistic regressions are cross-validated on the run's own subject folds:
    base = age + nWBV            full = age + nWBV + CNN score
Gain = AUROC(full) - AUROC(base), with
* a paired bootstrap 95% CI over subjects, and
* a permutation test: the CNN score is shuffled across subjects (breaking its link to the label but keeping age and
  nWBV intact), the whole cross-validation is repeated, and p = share of shuffles with a gain >= the observed one.

Caveat (stacking): the CNN score of a training subject in outer fold k comes from a CNN whose training set contained
fold k. The second-stage model only fits 3-4 weights, so this leak is small, and the permutation test repeats the
identical procedure under the null, but the gain should be read as approximate.

Usage:
    python scripts/incremental_value.py --runs results/resnet18_subject_level_binary_s0 ... [--min-age 60] --tag full
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import read_predictions  # noqa: E402


def cv_scores(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Out-of-fold P(CDR >= 0.5) per subject from a logistic regression on cols, using the run's folds."""
    out = np.zeros(len(df))
    for k in sorted(df["fold"].unique()):
        tr, te = df["fold"] != k, df["fold"] == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        clf.fit(df.loc[tr, cols], df.loc[tr, "label"])
        out[te.to_numpy()] = clf.predict_proba(df.loc[te, cols])[:, 1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--min-age", type=float, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/incremental_value"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    args.out.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(args.meta).groupby("subject_id")[["age", "nwbv"]].first()
    lines = [f"# Incremental value of the CNN over age + nWBV ({args.tag})\n",
             "AUROC of subject-level logistic regressions cross-validated on each run's subject folds. Gain CI: paired "
             f"bootstrap over subjects ({args.n_boot}); p: permutation of the CNN score ({args.n_perm}).\n",
             "| run | subjects | AUROC age+nWBV | AUROC CNN alone | AUROC age+nWBV+CNN | gain [95% CI] | permutation p |",
             "|---|---|---|---|---|---|---|"]
    for k, run in enumerate(args.runs):
        p = read_predictions(run)
        d = p.groupby("subject_id").agg(label=("label", "first"), fold=("fold", "first"), prob=("prob_1", "mean"))
        d = d.join(tab)
        if args.min_age is not None:
            d = d[d["age"] >= args.min_age]
        d = d.reset_index()
        q = d["prob"].clip(1e-4, 1 - 1e-4)
        d["cnn"] = np.log(q / (1 - q))
        y = d["label"].to_numpy()
        s_base = cv_scores(d, ["age", "nwbv"])
        s_full = cv_scores(d, ["age", "nwbv", "cnn"])
        a_base, a_full, a_cnn = roc_auc_score(y, s_base), roc_auc_score(y, s_full), roc_auc_score(y, d["cnn"])
        gain = a_full - a_base
        rng = np.random.default_rng(k)
        boots = []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) < 2:
                continue
            boots.append(roc_auc_score(y[i], s_full[i]) - roc_auc_score(y[i], s_base[i]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        null = []
        for _ in range(args.n_perm):
            dp = d.copy()
            dp["cnn"] = rng.permutation(dp["cnn"].to_numpy())
            null.append(roc_auc_score(y, cv_scores(dp, ["age", "nwbv", "cnn"])) - a_base)
        pval = (1 + np.sum(np.array(null) >= gain)) / (1 + len(null))
        lines.append(f"| {run.name} | {len(d)} | {a_base:.3f} | {a_cnn:.3f} | {a_full:.3f} | {gain:+.3f} "
                     f"[{lo:+.3f}, {hi:+.3f}] | {pval:.3f} |")
        print(lines[-1])
    (args.out / f"{args.tag}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
