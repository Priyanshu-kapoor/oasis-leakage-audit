"""Is the CNN score a stable property of the person? Test-retest reliability from existing out-of-fold predictions.

Scan score = logit of the mean slice probability over that scan's 61 slices. For each run:
* ICC(1,1): share of scan-score variance that lies between subjects (one-way random-effects ANOVA over subjects with
  >= 2 scans). 1 = every repeat gives the same score; 0 = repeats are as different as different people.
* typical absolute difference between two repeat scans of the same session, vs between sessions MR1/MR2 of the same
  subject (19 subjects, all non-demented), vs between two random subjects;
* AUROC when each subject is scored from ONE random scan instead of the mean of all.

Usage:
    python scripts/reliability.py --runs results/resnet18_subject_level_binary_s0 ...  -> results/reliability.md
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


def icc1(df: pd.DataFrame) -> float:
    """One-way random-effects ICC(1,1) of `score` grouped by `subject_id` (unbalanced groups, k0 correction)."""
    g = df.groupby("subject_id")["score"]
    n_i = g.size()
    df = df[df["subject_id"].isin(n_i[n_i >= 2].index)]
    g = df.groupby("subject_id")["score"]
    n_i, means = g.size(), g.mean()
    N, k = len(df), len(n_i)
    grand = df["score"].mean()
    msb = (n_i * (means - grand) ** 2).sum() / (k - 1)
    msw = ((df["score"] - df["subject_id"].map(means)) ** 2).sum() / (N - k)
    k0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/reliability.md"))
    args = ap.parse_args()
    lines = ["# Test-retest reliability of the CNN score (scan score = logit of mean slice probability)\n",
             "| run | ICC(1,1) over scans | median abs diff: repeat scans, same session | MR1 vs MR2 (n subj) | "
             "two random subjects | AUROC one random scan (mean of 200 draws) | AUROC all scans |",
             "|---|---|---|---|---|---|---|"]
    for run in args.runs:
        p = read_predictions(run)
        if "session" not in p:  # MIL predictions are one row per scan without a session column
            p["session"] = p["scan_id"].str.extract(r"_(MR\d)_")[0]
        s = p.groupby(["subject_id", "session", "scan_id"]).agg(label=("label", "first"), q=("prob_1", "mean")).reset_index()
        q = s["q"].clip(1e-4, 1 - 1e-4)
        s["score"] = np.log(q / (1 - q))
        rng = np.random.default_rng(0)
        same = []
        for _, d in s.groupby(["subject_id", "session"]):
            v = d["score"].to_numpy()
            same += [abs(a - b) for i, a in enumerate(v) for b in v[i + 1:]]
        ses = s.groupby(["subject_id", "session"])["score"].mean().unstack()
        cross = (ses["MR1"] - ses["MR2"]).abs().dropna() if "MR2" in ses else pd.Series(dtype=float)
        cross_txt = f"{np.median(cross):.2f}" if len(cross) else "-"
        subj = s.groupby("subject_id")["score"].mean().to_numpy()
        rand = np.abs(rng.choice(subj, 5000) - rng.choice(subj, 5000))
        lab = s.groupby("subject_id")["label"].first()
        one = [roc_auc_score(lab, s.groupby("subject_id").sample(1, random_state=int(r)).set_index("subject_id")
                             .loc[lab.index, "score"]) for r in rng.integers(0, 10**6, 200)]
        all_ = roc_auc_score(lab, s.groupby("subject_id")["score"].mean().loc[lab.index])
        lines.append(f"| {run.name} | {icc1(s):.3f} | {np.median(same):.2f} | {cross_txt} ({len(cross)}) | "
                     f"{np.median(rand):.2f} | {np.mean(one):.3f} (sd {np.std(one):.3f}) | {all_:.3f} |")
        print(lines[-1])
    args.out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
