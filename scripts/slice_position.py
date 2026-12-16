"""Task 2: how performance depends on the slice position (one model trained on all slices, evaluated per slice bin).

For each run (subject-level splits only, so the numbers are honest) and each slice-index bin:
* slice-level balanced accuracy and AUROC on the slices of that bin;
* subject-level metrics when each subject is scored ONLY from its slices in that bin (mean probability);
* 95% CIs by bootstrap over subjects.
Several runs (e.g. seeds) are summarised as mean and sd across runs, plus the CI of the pooled-seed mean curve.

Usage:
    python scripts/slice_position.py --runs results/resnet18_subject_level_binary_s0 [...] --tag subject_level
Writes results/slice_position/<tag>.csv, <tag>.md and <tag>.png.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import aggregate_subjects, point_metrics, prob_columns, read_predictions  # noqa: E402


def bin_slices(idx: pd.Series, width: int) -> pd.Series:
    """Bin label 'a-b' for slice indices (last bin absorbs the remainder, e.g. 150-160)."""
    lo, hi = int(idx.min()), int(idx.max())
    starts = list(range(lo, hi + 1, width))
    if hi - starts[-1] + 1 < width // 2 and len(starts) > 1:
        starts = starts[:-1]
    edges = starts + [hi + 1]
    labels = [f"{edges[i]}-{edges[i + 1] - 1}" for i in range(len(starts))]
    return pd.cut(idx, bins=edges, right=False, labels=labels).astype(str)


def metrics_for(df: pd.DataFrame, n_classes: int, rng: np.random.Generator, n_boot: int) -> dict:
    """Slice and subject (mean prob) metrics with subject-bootstrap CIs for one bin of one run."""
    pc = prob_columns(df)
    agg = aggregate_subjects(df, "mean_prob").set_index("subject_id")
    subj = agg.index.to_numpy()
    rows = df.groupby("subject_id").indices
    y, P = df["label"].to_numpy(), df[pc].to_numpy()

    def compute(s: np.ndarray) -> tuple[float, float, float, float]:
        r = np.concatenate([rows[x] for x in s])
        ms = point_metrics(y[r], P[r], n_classes)
        a = agg.loc[s]
        mj = point_metrics(a["label"].to_numpy(), a[pc].to_numpy(), n_classes)
        return ms["balanced_accuracy"], ms["auroc"], mj["balanced_accuracy"], mj["auroc"]

    est = compute(subj)
    boot = np.array([compute(subj[rng.integers(0, len(subj), len(subj))]) for _ in range(n_boot)])
    names = ["slice_bacc", "slice_auroc", "subject_bacc", "subject_auroc"]
    out = {"n_subjects": len(subj), "n_images": len(df)}
    for i, n in enumerate(names):
        out[n] = est[i]
        out[n + "_lo"], out[n + "_hi"] = np.nanpercentile(boot[:, i], [2.5, 97.5])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bin-width", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--min-age", type=float, default=None, help="restrict evaluation to subjects with age >= this")
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/slice_position"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    args.out.mkdir(parents=True, exist_ok=True)
    age = pd.read_csv(args.meta).groupby("subject_id")["age"].first() if args.min_age is not None else None
    rows = []
    for k, run in enumerate(args.runs):
        df = read_predictions(run)
        if age is not None:
            df = df[df["subject_id"].map(age) >= args.min_age]
        n_classes = len(prob_columns(df))
        df["bin"] = bin_slices(df["slice_index"], args.bin_width)
        rng = np.random.default_rng(k)
        for b, d in df.groupby("bin", sort=False):
            r = metrics_for(d, n_classes, rng, args.n_boot)
            rows.append({"run": run.name, "bin": b, "bin_start": int(b.split("-")[0])} | r)
        r = metrics_for(df, n_classes, rng, args.n_boot)
        rows.append({"run": run.name, "bin": "all", "bin_start": 999} | r)
        print(f"done {run.name}")
    res = pd.DataFrame(rows).sort_values(["run", "bin_start"])
    res.to_csv(args.out / f"{args.tag}.csv", index=False)
    # summary across runs: mean, sd across runs; mean of per-run CI bounds as a rough interval
    g = res.groupby(["bin_start", "bin"], sort=True)
    summ = g.agg(n_runs=("run", "nunique"), n_subjects=("n_subjects", "first"),
                 subject_bacc=("subject_bacc", "mean"), subject_bacc_sd=("subject_bacc", "std"),
                 subject_auroc=("subject_auroc", "mean"), subject_auroc_sd=("subject_auroc", "std"),
                 slice_auroc=("slice_auroc", "mean"), slice_auroc_sd=("slice_auroc", "std"),
                 subject_auroc_lo=("subject_auroc_lo", "mean"), subject_auroc_hi=("subject_auroc_hi", "mean"),
                 ).reset_index()
    lines = [f"# Performance vs slice position ({args.tag})\n",
             f"Runs: {', '.join(r.name for r in args.runs)}. Evaluation restricted to age >= {args.min_age}." if args.min_age
             else f"Runs: {', '.join(r.name for r in args.runs)}.",
             "Mean across runs (sd across runs). CI = mean over runs of the per-run 95% subject-bootstrap CI.\n",
             "| slice bin | subjects | subject bal. acc | subject AUROC [CI] | slice AUROC |", "|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        sd = lambda v: "" if np.isnan(v) else f" ({v:.3f})"
        lines.append(f"| {r['bin']} | {r['n_subjects']} | {r['subject_bacc']:.3f}{sd(r['subject_bacc_sd'])} | "
                     f"{r['subject_auroc']:.3f}{sd(r['subject_auroc_sd'])} [{r['subject_auroc_lo']:.3f}, {r['subject_auroc_hi']:.3f}] | "
                     f"{r['slice_auroc']:.3f}{sd(r['slice_auroc_sd'])} |")
    (args.out / f"{args.tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    # plot: per-run subject AUROC per bin with CI band of the first run, and the mean
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = res[res["bin"] != "all"]
    for run, d in bins.groupby("run"):
        ax.plot(d["bin_start"], d["subject_auroc"], "o-", alpha=0.5, label=run.replace("resnet18_", ""))
        ax.fill_between(d["bin_start"], d["subject_auroc_lo"], d["subject_auroc_hi"], alpha=0.08)
    m = summ[summ["bin"] != "all"]
    ax.plot(m["bin_start"], m["subject_auroc"], "k-", lw=2, label="mean over runs")
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_xticks(m["bin_start"])
    ax.set_xticklabels(m["bin"], rotation=0)
    ax.set(xlabel="slice index bin", ylabel="subject AUROC (slices of this bin only)",
           title=f"Performance vs slice position: {args.tag}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / f"{args.tag}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
