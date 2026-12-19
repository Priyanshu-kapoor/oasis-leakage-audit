"""Two-panel summary figure for the write-up: (a) leakage dose-response and split gradient, (b) subject AUROC of
every approach on all subjects vs the age >= 60 cohort. Reads metrics.json files and result tables; 3 seeds unless
noted. Writes results/summary_figure.png and results/leakage_dose.md.

Usage:
    python scripts/summary_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results")


def auc(run: str) -> float:
    """Subject AUROC (mean-probability aggregation) of one run."""
    return json.loads((R / run / "metrics.json").read_text())["subject_mean_prob"]["auroc"]


def bacc(run: str) -> float:
    """Subject balanced accuracy of one run."""
    return json.loads((R / run / "metrics.json").read_text())["subject_mean_prob"]["balanced_accuracy"]


def seeds(fmt: str, f=auc) -> tuple[float, float]:
    """Mean and sd over seeds 0-2 of a run-name pattern."""
    v = [f(fmt.format(s)) for s in range(3)]
    return float(np.mean(v)), float(np.std(v, ddof=1))


def main() -> None:
    doses = [0, 1, 3, 10, 61]
    names = ["resnet18_subject_level_binary_s{}"] + [f"leak{k}_subject_level_binary_s{{}}" for k in doses[1:]]
    a = [seeds(n) for n in names]
    b = [seeds(n, bacc) for n in names]
    scan, rand = seeds("resnet18_scan_level_binary_s{}"), seeds("resnet18_random_image_binary_s{}")
    lines = ["# Leakage dose-response (subject split; k random images of each test subject moved into training)\n",
             "| leaked images per test subject | subject bal. acc | subject AUROC |", "|---|---|---|"]
    for k, (m1, s1), (m2, s2) in zip(doses, b, a):
        lines.append(f"| {k} | {m1:.3f} +/- {s1:.3f} | {m2:.3f} +/- {s2:.3f} |")
    lines.append(f"| all other scans (scan-level split) | {seeds('resnet18_scan_level_binary_s{}', bacc)[0]:.3f} | {scan[0]:.3f} |")
    lines.append(f"| everything (random-image split) | 1.000 | {rand[0]:.3f} |")
    lines.append("\nMean +/- sd over seeds 0-2.")
    (R / "leakage_dose.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(doses) + 2)
    m = [v[0] for v in a] + [scan[0], rand[0]]
    s = [v[1] for v in a] + [scan[1], rand[1]]
    ax[0].errorbar(x, m, yerr=s, fmt="o-", color="#2a6f97", capsize=3)
    ax[0].set_xticks(x, ["0\n(subject\nsplit)", "1", "3", "10", "61", "scan\nsplit", "random\nsplit"], fontsize=8)
    ax[0].set(xlabel="leaked images per test subject", ylabel="subject AUROC", ylim=(0.8, 1.01),
              title="(a) Leakage acts like a dose")
    ax[0].grid(alpha=0.3)

    rows = [("age alone", 0.844, 0.457), ("image border", 0.656, 0.598), ("intensity histogram", 0.880, 0.690),
            ("nWBV (1 number)", 0.904, 0.705), ("CNN predicting nWBV", 0.891, 0.666),
            ("ResNet-18", seeds("resnet18_subject_level_binary_s{}")[0], seeds("resnet18_subject_level_age60_binary_s{}")[0]),
            ("ResNet-18, brain only", seeds("mask_inner_subject_level_binary_s{}")[0], seeds("mask_inner_subject_level_age60_binary_s{}")[0]),
            ("ResNet-18, skull only", seeds("mask_rim_subject_level_binary_s{}")[0], seeds("mask_rim_subject_level_age60_binary_s{}")[0])]
    y = np.arange(len(rows))[::-1]
    ax[1].barh(y + 0.2, [r[1] for r in rows], 0.4, label="all subjects", color="#9ecae1")
    ax[1].barh(y - 0.2, [r[2] for r in rows], 0.4, label="age >= 60", color="#2a6f97")
    ax[1].axvline(0.5, color="grey", lw=0.8, ls="--")
    ax[1].set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax[1].set(xlim=(0.4, 1.0), xlabel="subject AUROC (subject split, mean of 3 seeds)",
              title="(b) What predicts dementia, with and without the age gap")
    ax[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(R / "summary_figure.png", dpi=200)


if __name__ == "__main__":
    main()
