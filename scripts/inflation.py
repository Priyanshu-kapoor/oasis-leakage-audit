"""Leakage-gradient table: metrics per split type at slice and subject level, and the inflation relative to a
reference run, with a PAIRED bootstrap over subjects.

Paired means: in each resample the same subjects are drawn for both runs, so the CI of the difference reflects
only the disagreement between the runs, not which subjects happened to be sampled.

Usage:
    python scripts/inflation.py --runs results/resnet18_random_image_binary_s0 results/resnet18_scan_level_binary_s0 \
        results/resnet18_subject_level_binary_s0 --reference results/resnet18_subject_level_binary_s0 \
        --out results/inflation_resnet18_binary_s0.md
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import aggregate_subjects, point_metrics, prob_columns, read_predictions  # noqa: E402

METRICS = ("balanced_accuracy", "auroc", "macro_f1")


def level_metrics(df: pd.DataFrame, subjects: np.ndarray, n_classes: int, slice_rows: dict, agg: pd.DataFrame) -> dict:
    """Slice- and subject-level metrics on a (possibly resampled) list of subjects."""
    pc = prob_columns(df)
    rows = np.concatenate([slice_rows[s] for s in subjects])
    ms = point_metrics(df["label"].to_numpy()[rows], df[pc].to_numpy()[rows], n_classes)
    a = agg.loc[subjects]
    mj = point_metrics(a["label"].to_numpy(), a[pc].to_numpy(), n_classes)
    return {("slice", k): ms[k] for k in METRICS} | {("subject", k): mj[k] for k in METRICS}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    preds = {r: read_predictions(r) for r in args.runs}
    if args.reference not in preds:
        preds[args.reference] = read_predictions(args.reference)
    n_classes = len(prob_columns(preds[args.reference]))
    prep = {}
    for r, df in preds.items():
        prep[r] = (df, df.groupby("subject_id").indices, aggregate_subjects(df, "mean_prob").set_index("subject_id"))
    rng = np.random.default_rng(args.seed)
    ref_df, ref_rows, ref_agg = prep[args.reference]
    lines = [f"# Leakage gradient (reference: `{args.reference.name}`)\n",
             f"Point estimate [95% bootstrap CI over subjects, {args.n_boot} resamples]. Subject level = mean slice probability.",
             "Inflation = run minus reference on the SAME subjects (paired resampling).\n",
             "| run | subjects | slice bal. acc | subject bal. acc | slice AUROC | subject AUROC | "
             "inflation bal. acc (slice) | inflation bal. acc (subject) | inflation AUROC (subject) |",
             "|---|---|---|---|---|---|---|---|---|"]
    out_json = {}
    for r in args.runs:
        df, rows, agg = prep[r]
        subj = np.array(sorted(set(agg.index)))
        shared = np.array(sorted(set(subj) & set(ref_agg.index)))
        own = level_metrics(df, subj, n_classes, rows, agg)
        own_b = {k: [] for k in own}
        diff = {k: [] for k in own}
        for _ in range(args.n_boot):
            s = subj[rng.integers(0, len(subj), len(subj))]
            m = level_metrics(df, s, n_classes, rows, agg)
            for k in own:
                own_b[k].append(m[k])
            s2 = shared[rng.integers(0, len(shared), len(shared))]
            a = level_metrics(df, s2, n_classes, rows, agg)
            b = level_metrics(ref_df, s2, n_classes, ref_rows, ref_agg)
            for k in own:
                diff[k].append(a[k] - b[k])
        own_shared = level_metrics(df, shared, n_classes, rows, agg)
        ref_shared = level_metrics(ref_df, shared, n_classes, ref_rows, ref_agg)

        def ci(v: list[float]) -> tuple[float, float]:
            x = np.asarray(v, float)
            x = x[~np.isnan(x)]
            return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))

        def cell(est: float, v: list[float], sign: bool = False) -> str:
            lo, hi = ci(v)
            f = "+.3f" if sign else ".3f"
            return f"{est:{f}} [{lo:{f}}, {hi:{f}}]"

        d_est = {k: own_shared[k] - ref_shared[k] for k in own}
        lines.append(f"| {r.name} | {len(subj)} | {cell(own[('slice', 'balanced_accuracy')], own_b[('slice', 'balanced_accuracy')])} | "
                     f"{cell(own[('subject', 'balanced_accuracy')], own_b[('subject', 'balanced_accuracy')])} | "
                     f"{cell(own[('slice', 'auroc')], own_b[('slice', 'auroc')])} | "
                     f"{cell(own[('subject', 'auroc')], own_b[('subject', 'auroc')])} | "
                     f"{cell(d_est[('slice', 'balanced_accuracy')], diff[('slice', 'balanced_accuracy')], True)} | "
                     f"{cell(d_est[('subject', 'balanced_accuracy')], diff[('subject', 'balanced_accuracy')], True)} | "
                     f"{cell(d_est[('subject', 'auroc')], diff[('subject', 'auroc')], True)} |")
        out_json[r.name] = {"n_subjects": len(subj), "n_shared_with_reference": len(shared),
                            "metrics": {f"{a}_{b}": [own[(a, b)], *ci(own_b[(a, b)])] for a, b in own},
                            "inflation_vs_reference": {f"{a}_{b}": [d_est[(a, b)], *ci(diff[(a, b)])] for a, b in own}}
    lines.append("\nRuns on a subset of subjects (e.g. age >= 60) are compared with the reference on their shared subjects only.")
    args.out.write_text("\n".join(lines), encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(out_json, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
