"""Invariants of the CV splits, on synthetic metadata shaped like the real data and (if present) on the real cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.splits import SUBJECT_SPLITS, inner_val_split, make_folds

REAL_META = Path(__file__).resolve().parents[1] / "data" / "cache" / "meta.csv"


def synthetic_meta(n_subjects: int = 60, seed: int = 0) -> pd.DataFrame:
    """Subjects with 1-2 sessions, 1-4 mpr scans, 10 slices each; imbalanced classes; ages 20-90."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        cls = rng.choice(4, p=[0.6, 0.2, 0.15, 0.05])
        age = int(rng.integers(20, 90))
        for ses in (["MR1", "MR2"] if rng.random() < 0.2 else ["MR1"]):
            for scan in range(1, int(rng.integers(1, 5)) + 1):
                for sl in range(100, 110):
                    sid = f"OAS1_{s:04d}"
                    rows.append({"subject_id": sid, "session": ses, "scan": scan,
                                 "scan_id": f"{sid}_{ses}_mpr-{scan}", "slice_index": sl,
                                 "cdr_class": int(cls), "age": age})
    df = pd.DataFrame(rows)
    df.insert(0, "image_id", np.arange(len(df)))
    return df


def metas():
    yield "synthetic", synthetic_meta()
    if REAL_META.exists():
        yield "real", pd.read_csv(REAL_META)


@pytest.mark.parametrize("split", ["random_image", "scan_level", "subject_level", "subject_level_age60"])
@pytest.mark.parametrize("task", ["binary", "3class"])
def test_every_image_once(split: str, task: str) -> None:
    for name, meta in metas():
        f = make_folds(meta, split, task, n_folds=5, seed=0)
        expected = meta if split != "subject_level_age60" else meta[meta["age"] >= 60]
        assert f["image_id"].is_unique, name
        assert set(f["image_id"]) == set(expected["image_id"]), name
        assert set(f["fold"]) == set(range(5)), name


@pytest.mark.parametrize("split", SUBJECT_SPLITS)
def test_no_subject_in_two_folds(split: str) -> None:
    for name, meta in metas():
        f = make_folds(meta, split, "binary", n_folds=5, seed=0)
        assert (f.groupby("subject_id")["fold"].nunique() == 1).all(), name


def test_scan_level_keeps_scans_together() -> None:
    for name, meta in metas():
        f = make_folds(meta, "scan_level", "binary", n_folds=5, seed=0).merge(meta[["image_id", "scan_id"]], on="image_id")
        assert (f.groupby("scan_id")["fold"].nunique() == 1).all(), name


def test_random_split_does_leak_subjects() -> None:
    """Sanity check of the test itself: the random split SHOULD put subjects in several folds."""
    f = make_folds(synthetic_meta(), "random_image", "binary", n_folds=5, seed=0)
    assert (f.groupby("subject_id")["fold"].nunique() > 1).mean() > 0.9


@pytest.mark.parametrize("split", ["random_image", "scan_level", "subject_level"])
def test_class_ratios_roughly_preserved(split: str) -> None:
    for name, meta in metas():
        f = make_folds(meta, split, "binary", n_folds=5, seed=0)
        overall = f["label"].mean()
        per_fold = f.groupby("fold")["label"].mean()
        tol = 0.02 if split == "random_image" else 0.15  # grouped splits can only balance whole subjects
        assert (per_fold - overall).abs().max() < tol, (name, per_fold.to_dict(), overall)


def test_age60_filter() -> None:
    meta = synthetic_meta()
    f = make_folds(meta, "subject_level_age60", "binary", n_folds=5, seed=0)
    ages = meta.set_index("image_id").loc[f["image_id"], "age"]
    assert (ages >= 60).all()


def test_inner_val_has_same_grouping() -> None:
    meta = synthetic_meta()
    f = make_folds(meta, "subject_level", "binary", n_folds=5, seed=0)
    tr = f[f["fold"] != 0].reset_index(drop=True)
    m = inner_val_split(tr, "subject_level", seed=0)
    assert m.any() and (~m).any()
    assert not set(tr.loc[m, "subject_id"]) & set(tr.loc[~m, "subject_id"])


def test_different_seeds_give_different_folds() -> None:
    meta = synthetic_meta()
    a = make_folds(meta, "subject_level", "binary", seed=0)
    b = make_folds(meta, "subject_level", "binary", seed=1)
    assert not (a["fold"].to_numpy() == b["fold"].to_numpy()).all()
