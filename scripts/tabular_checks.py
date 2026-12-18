"""Subject-level logistic regression on table variables (age, nWBV = normalised whole-brain volume, both) with the
same subject folds as the CNN. nWBV is an image-derived atrophy measure from the OASIS table, used here to ask
whether a single global atrophy number explains what the intensity-histogram probe finds.

Usage:
    python scripts/tabular_checks.py --seeds 0 1 2      -> results/tabular_checks.md
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import evaluate_predictions  # noqa: E402

FEATURES = {"age": ["age"], "nWBV": ["nwbv"], "age + nWBV": ["age", "nwbv"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    ap.add_argument("--splits", type=Path, default=Path("results/splits"))
    ap.add_argument("--out", type=Path, default=Path("results/tabular_checks.md"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    subj = pd.read_csv(args.meta).groupby("subject_id")[["age", "nwbv"]].first()
    lines = ["# Table-variable classifiers (subject folds as the CNN)\n",
             "Subject AUROC / balanced accuracy: mean over seeds [envelope of per-seed 95% subject-bootstrap CIs].\n",
             "| cohort | features | subject AUROC | subject bal. acc |", "|---|---|---|---|"]
    for split in ("subject_level", "subject_level_age60"):
        for name, cols in FEATURES.items():
            au, ba, lo, hi = [], [], [], []
            for seed in args.seeds:
                f = pd.read_csv(args.splits / f"{split}_binary_seed{seed}_subjects.csv").join(subj, on="subject_id")
                parts = []
                for k in range(5):
                    tr, te = f[f["fold"] != k], f[f["fold"] == k]
                    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(tr[cols], tr["label"])
                    p = clf.predict_proba(te[cols])
                    d = te[["subject_id", "label", "fold"]].copy()
                    d["prob_0"], d["prob_1"] = p[:, 0], p[:, 1]
                    parts.append(d)
                r = evaluate_predictions(pd.concat(parts), 2, n_boot=1000, seed=seed)
                au.append(r["subject_mean_prob"]["auroc"])
                ba.append(r["subject_mean_prob"]["balanced_accuracy"])
                c = r["ci95_subject_bootstrap"]["subject_mean_prob"]["auroc"]
                lo.append(c[0])
                hi.append(c[1])
            lines.append(f"| {split} | {name} | {np.mean(au):.3f} [{min(lo):.3f}, {max(hi):.3f}] | {np.mean(ba):.3f} |")
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
