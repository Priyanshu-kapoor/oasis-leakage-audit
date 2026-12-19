"""What does the CNN's subject score track? Spearman correlation of the out-of-fold subject score (logit of the mean
slice probability) with nWBV, age and MMSE: all subjects, within CDR 0, within CDR >= 0.5, and at age >= 60.
Also the partial correlation with the label after removing age and nWBV (rank-based residuals).

Usage:
    python scripts/score_correlates.py --runs results/resnet18_subject_level_binary_s0 ...  -> results/score_correlates.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import read_predictions  # noqa: E402


def residual(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Residual of rank(y) after a linear fit on ranks of the columns of X."""
    R = np.column_stack([np.ones(len(y))] + [rankdata(c) for c in X.T])
    ry = rankdata(y)
    beta, *_ = np.linalg.lstsq(R, ry, rcond=None)
    return ry - R @ beta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/score_correlates.md"))
    args = ap.parse_args()
    tab = pd.read_csv(args.meta).groupby("subject_id")[["age", "nwbv", "mmse"]].first()
    rows = []
    for run in args.runs:
        d = read_predictions(run).groupby("subject_id").agg(label=("label", "first"), p=("prob_1", "mean")).join(tab)
        q = d["p"].clip(1e-4, 1 - 1e-4)
        d["score"] = np.log(q / (1 - q))
        groups = {"all": d, "CDR 0": d[d.label == 0], "CDR >= 0.5": d[d.label == 1], "age >= 60": d[d.age >= 60],
                  "CDR 0, age >= 60": d[(d.label == 0) & (d.age >= 60)]}
        for g, x in groups.items():
            r = {"run": run.name, "group": g, "n": len(x)}
            for v in ("nwbv", "age", "mmse"):
                y = x[["score", v]].dropna()
                r[v] = spearmanr(y["score"], y[v])[0] if len(y) > 5 else np.nan
                r[f"n_{v}"] = len(y)
            rows.append(r)
        e = d.dropna(subset=["age", "nwbv"])
        pr = spearmanr(residual(e["score"].to_numpy(), e[["age", "nwbv"]].to_numpy()),
                       residual(e["label"].to_numpy(), e[["age", "nwbv"]].to_numpy()))[0]
        rows.append({"run": run.name, "group": "partial r(score, label | age, nWBV)", "n": len(e), "nwbv": pr})
    t = pd.DataFrame(rows)
    lines = ["# What the CNN subject score correlates with (Spearman rho; out-of-fold scores)\n",
             "| run | group | n | rho with nWBV | rho with age | rho with MMSE |", "|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        f = lambda v: "" if pd.isna(v) else f"{v:+.2f}"  # noqa: E731
        if r["group"].startswith("partial"):
            lines.append(f"| {r['run']} | {r['group']} | {r['n']} | {f(r['nwbv'])} (partial) | | |")
        else:
            lines.append(f"| {r['run']} | {r['group']} | {r['n']} | {f(r['nwbv'])} | {f(r['age'])} | "
                         f"{f(r['mmse'])} (n={int(r['n_mmse'])}) |")
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
