"""Summarise the attention-MIL runs: subject metrics over seeds, and mean attention weight per slice band.

Usage:
    python scripts/mil_summary.py      -> results/mil_summary.md, results/mil_attention_by_slice.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    res = Path("results")
    lines = ["# Attention-MIL (src/mil.py) vs ResNet-18 slice averaging, subject-level splits\n",
             "Mean +/- sd over 3 seeds; per-seed 95% subject-bootstrap CI envelope in brackets.\n",
             "| model | cohort | subject bal. acc | subject AUROC |", "|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cohort in ("subject_level", "subject_level_age60"):
        for model, pre in (("ResNet-18 + mean prob", "resnet18"), ("attention-MIL", "mil")):
            b, a, lo, hi = [], [], [], []
            for s in range(3):
                r = json.loads((res / f"{pre}_{cohort}_binary_s{s}" / "metrics.json").read_text())
                b.append(r["subject_mean_prob"]["balanced_accuracy"])
                a.append(r["subject_mean_prob"]["auroc"])
                c = r["ci95_subject_bootstrap"]["subject_mean_prob"]["auroc"]
                lo.append(c[0])
                hi.append(c[1])
            lines.append(f"| {model} | {cohort} | {np.mean(b):.3f} +/- {np.std(b, ddof=1):.3f} | "
                         f"{np.mean(a):.3f} +/- {np.std(a, ddof=1):.3f} [{min(lo):.3f}, {max(hi):.3f}] |")
        att = pd.concat([pd.read_csv(res / f"mil_{cohort}_binary_s{s}" / "attention.csv").assign(seed=s) for s in range(3)])
        att["rel"] = att["attention"] * att.groupby(["seed", "scan_id"])["attention"].transform("size")  # 1 = uniform
        prof = att.groupby(["seed", "slice_index"])["rel"].mean().unstack(0)
        m, sd = prof.mean(axis=1), prof.std(axis=1)
        ax.plot(m.index, m, label=cohort)
        ax.fill_between(m.index, m - sd, m + sd, alpha=0.2)
        bands = att.assign(band=(att["slice_index"] // 10) * 10).groupby(["band", "label"])["rel"].mean().unstack()
        lines.append(f"\nRelative attention by 10-slice band ({cohort}; 1.0 = uniform weight; columns = label 0 / 1):\n")
        lines.append("| band | CDR 0 | CDR >= 0.5 |")
        lines.append("|---|---|---|")
        for band, r in bands.iterrows():
            lines.append(f"| {band}-{band + 9} | {r[0]:.2f} | {r[1]:.2f} |")
        lines.append("\n| model | cohort | subject bal. acc | subject AUROC |\n|---|---|---|---|" if cohort == "subject_level" else "")
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set(xlabel="slice index (inferior -> superior)", ylabel="relative attention (1 = uniform)",
           title="Attention-MIL: where the model looks (mean +/- sd over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "mil_attention_by_slice.png", dpi=130)
    (res / "mil_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
