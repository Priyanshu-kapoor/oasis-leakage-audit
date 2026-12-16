"""Combine the per-seed leakage tables (scripts/inflation.py outputs) into mean +/- sd across seeds.

Usage:
    python scripts/seed_summary.py --seeds 0 1 2 --out results/inflation_resnet18_binary_seeds.md
The sd is across seeds (training randomness + fold assignment); the bracket is the range of the per-seed 95%
subject-bootstrap CIs (lowest lower bound, highest upper bound), a conservative envelope.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLITS = ["random_image", "scan_level", "subject_level", "subject_level_age60"]
COLS = [("metrics", "slice_balanced_accuracy", "slice bal. acc"),
        ("metrics", "subject_balanced_accuracy", "subject bal. acc"),
        ("metrics", "subject_auroc", "subject AUROC"),
        ("inflation_vs_reference", "slice_balanced_accuracy", "inflation slice bal. acc"),
        ("inflation_vs_reference", "subject_balanced_accuracy", "inflation subject bal. acc"),
        ("inflation_vs_reference", "subject_auroc", "inflation subject AUROC")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/inflation_resnet18_binary_seeds.md"))
    args = ap.parse_args()
    data = {s: json.loads((args.results / f"inflation_resnet18_binary_s{s}.json").read_text()) for s in args.seeds}
    lines = [f"# Leakage gradient, ResNet-18, binary, seeds {args.seeds}\n",
             "mean +/- sd across seeds [envelope of the per-seed 95% subject-bootstrap CIs]. "
             "Inflation = run minus the subject-level run of the same seed on the same subjects (paired).\n",
             "| split | " + " | ".join(c[2] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    summary = {}
    for sp in SPLITS:
        cells, summary[sp] = [], {}
        for grp, key, _ in COLS:
            v = np.array([data[s][f"resnet18_{sp}_binary_s{s}"][grp][key] for s in args.seeds])
            est, lo, hi = v[:, 0], v[:, 1].min(), v[:, 2].max()
            sign = "+" if grp.startswith("inflation") else ""
            cells.append(f"{est.mean():{sign}.3f} +/- {est.std(ddof=1):.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]")
            summary[sp][f"{grp}:{key}"] = {"mean": est.mean(), "sd": est.std(ddof=1), "per_seed": est.tolist(),
                                           "ci_envelope": [lo, hi]}
        lines.append(f"| {sp} | " + " | ".join(cells) + " |")
    lines.append("\nThe age >= 60 row's inflation compares, on the same 166 subjects, the age >= 60-trained model with the "
                 "full-cohort model.")
    args.out.write_text("\n".join(lines), encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
