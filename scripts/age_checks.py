"""Age-confound checks for Task 1.

1. The full-cohort subject-level CNN scored only on subjects aged >= 60.
2. A logistic regression on AGE ALONE, with the same subject folds, on the full cohort and on the age >= 60 cohort.

Usage:
    python scripts/age_checks.py --run results/resnet18_subject_level_binary_s0 --seed 0
Writes results/age_confound_checks.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import evaluate_predictions, read_predictions  # noqa: E402

KEYS = ("balanced_accuracy", "auroc")


def summarise(r: dict) -> dict:
    """Subject-level (mean prob) point estimate and CI for the headline metrics."""
    c = r["ci95_subject_bootstrap"]["subject_mean_prob"]
    return {k: [r["subject_mean_prob"][k], *c[k]] for k in KEYS} | {"n_subjects": r["n_subjects"]}


def age_only(folds_csv: Path, age: pd.Series, n_boot: int, seed: int) -> dict:
    """Cross-validated logistic regression with age as the only feature (one row per subject)."""
    f = pd.read_csv(folds_csv)
    f["age"] = f["subject_id"].map(age)
    parts = []
    for k in sorted(f["fold"].unique()):
        tr, te = f[f["fold"] != k], f[f["fold"] == k]
        clf = LogisticRegression(class_weight="balanced").fit(tr[["age"]], tr["label"])
        p = clf.predict_proba(te[["age"]])
        d = te[["subject_id", "label", "fold"]].copy()
        d["prob_0"], d["prob_1"] = p[:, 0], p[:, 1]
        parts.append(d)
    return summarise(evaluate_predictions(pd.concat(parts), 2, n_boot=n_boot, seed=seed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("results/resnet18_subject_level_binary_s0"))
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    ap.add_argument("--splits", type=Path, default=Path("results/splits"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results/age_confound_checks.json"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    age = pd.read_csv(args.meta).groupby("subject_id")["age"].first()
    p = read_predictions(args.run)
    out = {"full_cohort_model_on_age60_subjects":
           summarise(evaluate_predictions(p[p["subject_id"].map(age) >= 60], 2, n_boot=args.n_boot, seed=args.seed))}
    for split in ("subject_level", "subject_level_age60"):
        out[f"age_only_logreg_{split}"] = age_only(args.splits / f"{split}_binary_seed{args.seed}_subjects.csv",
                                                   age, args.n_boot, args.seed)
    args.out.write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
