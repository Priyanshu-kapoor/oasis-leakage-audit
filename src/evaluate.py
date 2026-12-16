"""Slice-level and subject-level evaluation with subject-level bootstrap CIs.

Input is a predictions table with one row per image and columns
``subject_id, label, prob_0 .. prob_{K-1}`` (plus optional ``fold``, ``slice_index`` ...).

Usage:
    python -m src.evaluate results/<run_name>            # re-reads predictions.csv, writes eval.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def prob_columns(df: pd.DataFrame) -> list[str]:
    """Return the prob_k columns in class order."""
    cols = sorted([c for c in df.columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))
    if not cols:
        raise ValueError("predictions table has no prob_* columns")
    return cols


def point_metrics(y: np.ndarray, prob: np.ndarray, n_classes: int, pred: np.ndarray | None = None) -> dict:
    """Balanced accuracy, macro-F1, accuracy, AUROC and confusion matrix for one set of predictions."""
    if pred is None:
        pred = prob.argmax(1)
    labels = list(range(n_classes))
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    out["auroc"] = _auroc(y, prob, n_classes)
    return out


def _auroc(y: np.ndarray, prob: np.ndarray, n_classes: int) -> float:
    """Binary AUROC on prob of class 1, or macro one-vs-rest AUROC. NaN if undefined."""
    present = np.unique(y)
    try:
        if n_classes == 2:
            if len(present) < 2:
                return float("nan")
            return float(roc_auc_score(y, prob[:, 1]))
        if len(present) < n_classes:
            # macro OvR over the classes that are present (renormalised probabilities)
            p = prob[:, present]
            p = p / p.sum(1, keepdims=True)
            if len(present) == 2:
                return float(roc_auc_score((y == present[1]).astype(int), p[:, 1]))
            if len(present) < 2:
                return float("nan")
            return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=present))
        return float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def aggregate_subjects(df: pd.DataFrame, rule: str = "mean_prob", topk_frac: float = 0.2) -> pd.DataFrame:
    """Collapse slice predictions to one row per subject.

    rule = mean_prob: average the slice probability vectors (primary rule).
    rule = majority: each slice votes its argmax; the subject probability is the vote share.
    rule = topk_mean: per class, mean of the top ``topk_frac`` slice probabilities, renormalised.
    """
    pcols = prob_columns(df)
    labels = df.groupby("subject_id")["label"].nunique()
    if (labels > 1).any():
        bad = labels[labels > 1].index.tolist()[:5]
        raise ValueError(f"subjects with more than one label, e.g. {bad}")
    g = df.groupby("subject_id", sort=True)
    lab = g["label"].first()
    if rule == "mean_prob":
        P = g[pcols].mean()
    elif rule == "majority":
        votes = df[pcols].to_numpy().argmax(1)
        onehot = np.eye(len(pcols))[votes]
        P = pd.DataFrame(onehot, columns=pcols, index=df.index).groupby(df["subject_id"]).mean()
    elif rule == "topk_mean":
        def topk(s: pd.Series) -> float:
            k = max(1, int(round(topk_frac * len(s))))
            return float(np.sort(s.to_numpy())[-k:].mean())
        P = g[pcols].agg(topk)
        P = P.div(P.sum(axis=1), axis=0)
    else:
        raise ValueError(f"unknown aggregation rule {rule}")
    out = P.copy()
    out["label"] = lab
    out["n_slices"] = g.size()
    return out.reset_index()


def majority_baseline(y: np.ndarray, n_classes: int) -> dict:
    """Metrics of always predicting the most frequent class (in the evaluated labels)."""
    maj = np.bincount(y, minlength=n_classes).argmax()
    prob = np.zeros((len(y), n_classes))
    prob[:, maj] = 1.0
    m = point_metrics(y, prob, n_classes)
    m["majority_class"] = int(maj)
    return m


def bootstrap_ci(df: pd.DataFrame, n_classes: int, n_boot: int = 1000, seed: int = 0,
                 rules: tuple[str, ...] = ("mean_prob", "majority")) -> dict:
    """95% percentile CIs, resampling SUBJECTS with replacement.

    Slice-level metrics use all slices of the resampled subjects (a subject drawn twice counts twice);
    subject-level metrics use the aggregated subject rows.
    """
    rng = np.random.default_rng(seed)
    pcols = prob_columns(df)
    subjects = np.array(sorted(df["subject_id"].unique()))
    slice_idx = df.groupby("subject_id").indices  # subject -> row positions
    y_slice = df["label"].to_numpy()
    p_slice = df[pcols].to_numpy()
    agg = {r: aggregate_subjects(df, r).set_index("subject_id").loc[subjects] for r in rules}
    keys = ["balanced_accuracy", "macro_f1", "accuracy", "auroc"]
    samples: dict[str, dict[str, list[float]]] = {"slice": {k: [] for k in keys}}
    for r in rules:
        samples[f"subject_{r}"] = {k: [] for k in keys}
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")  # single-class resamples
    for _ in range(n_boot):
        draw = rng.integers(0, len(subjects), len(subjects))
        rows = np.concatenate([slice_idx[s] for s in subjects[draw]])
        m = point_metrics(y_slice[rows], p_slice[rows], n_classes)
        for k in keys:
            samples["slice"][k].append(m[k])
        for r in rules:
            a = agg[r]
            m = point_metrics(a["label"].to_numpy()[draw], a[pcols].to_numpy()[draw], n_classes)
            for k in keys:
                samples[f"subject_{r}"][k].append(m[k])
    ci: dict[str, dict[str, list[float]]] = {}
    for level, d in samples.items():
        ci[level] = {}
        for k, v in d.items():
            arr = np.asarray(v, dtype=float)
            arr = arr[~np.isnan(arr)]
            ci[level][k] = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) else [float("nan")] * 2
    return ci


def evaluate_predictions(df: pd.DataFrame, n_classes: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """Full evaluation: slice level, subject level (mean prob, majority vote, top-k), baselines, CIs, per-fold."""
    pcols = prob_columns(df)
    if len(pcols) != n_classes:
        raise ValueError(f"expected {n_classes} prob columns, found {len(pcols)}")
    y = df["label"].to_numpy()
    res: dict = {"n_images": int(len(df)), "n_subjects": int(df["subject_id"].nunique())}
    res["slice"] = point_metrics(y, df[pcols].to_numpy(), n_classes)
    res["slice"]["majority_baseline"] = majority_baseline(y, n_classes)
    for rule in ("mean_prob", "majority", "topk_mean"):
        a = aggregate_subjects(df, rule)
        m = point_metrics(a["label"].to_numpy(), a[pcols].to_numpy(), n_classes)
        m["majority_baseline"] = majority_baseline(a["label"].to_numpy(), n_classes)
        res[f"subject_{rule}"] = m
    if "fold" in df.columns:
        per_fold = []
        for f, d in df.groupby("fold"):
            a = aggregate_subjects(d, "mean_prob")
            ms = point_metrics(d["label"].to_numpy(), d[pcols].to_numpy(), n_classes)
            mj = point_metrics(a["label"].to_numpy(), a[pcols].to_numpy(), n_classes)
            per_fold.append({"fold": int(f), "slice_bacc": ms["balanced_accuracy"], "slice_auroc": ms["auroc"],
                             "subject_bacc": mj["balanced_accuracy"], "subject_auroc": mj["auroc"],
                             "n_subjects": int(a.shape[0])})
        res["per_fold"] = per_fold
        for k in ("slice_bacc", "subject_bacc", "slice_auroc", "subject_auroc"):
            v = np.array([p[k] for p in per_fold], dtype=float)
            res[f"fold_mean_{k}"] = float(np.nanmean(v))
            res[f"fold_sd_{k}"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan")
    if n_boot > 0:
        res["ci95_subject_bootstrap"] = bootstrap_ci(df, n_classes, n_boot=n_boot, seed=seed)
        res["n_boot"] = n_boot
    return res


def summary_table(res: dict) -> str:
    """Small markdown table of the headline numbers."""
    lines = ["| level | bal. acc | macro-F1 | AUROC | majority-baseline bal. acc |", "|---|---|---|---|---|"]
    ci = res.get("ci95_subject_bootstrap", {})
    for lvl in ("slice", "subject_mean_prob", "subject_majority", "subject_topk_mean"):
        m = res[lvl]
        def fmt(k: str) -> str:
            c = ci.get(lvl, {}).get(k)
            return f"{m[k]:.3f}" + (f" [{c[0]:.3f}, {c[1]:.3f}]" if c else "")
        lines.append(f"| {lvl} | {fmt('balanced_accuracy')} | {fmt('macro_f1')} | {fmt('auroc')} | "
                     f"{m['majority_baseline']['balanced_accuracy']:.3f} |")
    return "\n".join(lines)


def read_predictions(run_dir: Path) -> pd.DataFrame:
    """Read predictions.csv, or the gzipped copy kept in git (predictions.csv.gz)."""
    run_dir = Path(run_dir)
    plain = run_dir / "predictions.csv"
    return pd.read_csv(plain if plain.exists() else run_dir / "predictions.csv.gz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    df = read_predictions(args.run_dir)
    n_classes = len(prob_columns(df))
    res = evaluate_predictions(df, n_classes, n_boot=args.n_boot, seed=args.seed)
    (args.run_dir / "eval.json").write_text(json.dumps(res, indent=2))
    print(summary_table(res))


if __name__ == "__main__":
    main()
