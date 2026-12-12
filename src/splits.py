"""Cross-validation splits for the leakage audit.

Four split types, all 5-fold and stratified by the task label:

* random_image        - every image is its own group (classic leaky split).
* scan_level          - group = one acquisition (subject + session + mpr-N): slices of one scan stay
                        together, but the other repeats/sessions of the same subject can be in other folds.
* subject_level       - group = subject: all scans and sessions of a subject in one fold (correct split).
* subject_level_age60 - subject_level restricted to subjects aged >= 60 (needs demographics).

Usage:
    python -m src.splits --meta data/cache/meta.csv --task binary --seeds 0 1 2
writes results/splits/<split>_<task>_seed<k>.csv (image -> fold) and, for subject splits,
results/splits/<split>_<task>_seed<k>_subjects.csv (subject -> fold).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.data.parse import task_labels

SPLIT_TYPES = ("random_image", "scan_level", "subject_level", "subject_level_age60")
SUBJECT_SPLITS = ("subject_level", "subject_level_age60")


def group_key(meta: pd.DataFrame, split: str) -> pd.Series:
    """Grouping variable that defines what must not be shared between folds."""
    if split == "random_image":
        return meta["image_id"].astype(str)
    if split == "scan_level":
        return meta["scan_id"].astype(str)
    if split in SUBJECT_SPLITS:
        return meta["subject_id"].astype(str)
    raise ValueError(f"unknown split {split}")


def eligible(meta: pd.DataFrame, split: str) -> pd.DataFrame:
    """Rows usable by this split (age filter for the age-matched split)."""
    if split == "subject_level_age60":
        if "age" not in meta.columns or meta["age"].isna().all():
            raise ValueError("subject_level_age60 needs an 'age' column (join demographics first)")
        return meta[meta["age"] >= 60]
    return meta


def make_folds(meta: pd.DataFrame, split: str, task: str, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Assign every eligible image to exactly one test fold. Returns image_id, subject_id, label, group, fold."""
    m = eligible(meta, split).reset_index(drop=True)
    y = task_labels(m["cdr_class"].to_numpy(), task)
    groups = group_key(m, split).to_numpy()
    fold = np.full(len(m), -1, dtype=int)
    if split == "random_image":
        # StratifiedGroupKFold with one group per image is equivalent to StratifiedKFold, which is much faster.
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        it = cv.split(np.zeros(len(m)), y)
    else:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        it = cv.split(np.zeros(len(m)), y, groups)
    for k, (_, test_idx) in enumerate(it):
        fold[test_idx] = k
    assert (fold >= 0).all(), "some images were not assigned a fold"
    return pd.DataFrame({"image_id": m["image_id"], "subject_id": m["subject_id"], "label": y,
                         "group": groups, "fold": fold})


def inner_val_split(train_df: pd.DataFrame, split: str, seed: int, val_frac_folds: int = 5) -> np.ndarray:
    """Boolean mask over train_df marking an inner validation set with the SAME grouping as the outer split.

    Used for epoch selection, so the outer test fold is never looked at during training.
    """
    groups = train_df["group"].to_numpy()
    y = train_df["label"].to_numpy()
    if split == "random_image":
        cv = StratifiedKFold(n_splits=val_frac_folds, shuffle=True, random_state=seed + 1000)
        _, val_idx = next(cv.split(np.zeros(len(y)), y))
    else:
        cv = StratifiedGroupKFold(n_splits=val_frac_folds, shuffle=True, random_state=seed + 1000)
        _, val_idx = next(cv.split(np.zeros(len(y)), y, groups))
    mask = np.zeros(len(y), dtype=bool)
    mask[val_idx] = True
    return mask


def subject_fold_table(folds: pd.DataFrame) -> pd.DataFrame:
    """subject -> fold for subject-level splits (raises if a subject spans folds)."""
    g = folds.groupby("subject_id")["fold"].nunique()
    if (g > 1).any():
        raise AssertionError(f"{int((g > 1).sum())} subjects appear in more than one fold")
    return folds.groupby("subject_id").agg(fold=("fold", "first"), label=("label", "first"),
                                           n_images=("image_id", "size")).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=Path("data/cache/meta.csv"))
    ap.add_argument("--task", default="binary")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results/splits"))
    args = ap.parse_args()
    meta = pd.read_csv(args.meta)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_TYPES:
        for seed in args.seeds:
            try:
                f = make_folds(meta, split, args.task, args.n_folds, seed)
            except ValueError as e:
                print(f"skip {split}: {e}")
                break
            stem = f"{split}_{args.task}_seed{seed}"
            f.to_csv(args.out / f"{stem}.csv", index=False)
            if split in SUBJECT_SPLITS:
                subject_fold_table(f).to_csv(args.out / f"{stem}_subjects.csv", index=False)
            share = f.groupby("fold")["subject_id"].nunique().to_dict()
            print(f"{stem}: {len(f)} images, subjects per fold {share}")


if __name__ == "__main__":
    main()
