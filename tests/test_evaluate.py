"""Checks of the evaluation code on hand-made predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluate import aggregate_subjects, evaluate_predictions


def toy() -> pd.DataFrame:
    rows = []
    for s, lab, p1 in [("A", 0, [0.1, 0.2, 0.9]), ("B", 1, [0.8, 0.7, 0.4]), ("C", 1, [0.6, 0.6, 0.6]), ("D", 0, [0.3, 0.3, 0.3])]:
        for i, p in enumerate(p1):
            rows.append({"subject_id": s, "label": lab, "prob_0": 1 - p, "prob_1": p, "fold": i % 2, "slice_index": i})
    return pd.DataFrame(rows)


def test_mean_prob_aggregation() -> None:
    a = aggregate_subjects(toy(), "mean_prob").set_index("subject_id")
    assert np.isclose(a.loc["A", "prob_1"], 0.4)
    assert np.isclose(a.loc["B", "prob_1"], (0.8 + 0.7 + 0.4) / 3)


def test_majority_vote() -> None:
    a = aggregate_subjects(toy(), "majority").set_index("subject_id")
    assert np.isclose(a.loc["A", "prob_1"], 1 / 3)  # one of three slices votes class 1
    assert np.isclose(a.loc["B", "prob_1"], 2 / 3)


def test_perfect_subject_level() -> None:
    r = evaluate_predictions(toy(), 2, n_boot=50, seed=0)
    assert r["subject_mean_prob"]["balanced_accuracy"] == 1.0
    assert r["subject_mean_prob"]["auroc"] == 1.0
    assert r["slice"]["balanced_accuracy"] < 1.0
    assert r["slice"]["majority_baseline"]["balanced_accuracy"] == 0.5
    lo, hi = r["ci95_subject_bootstrap"]["slice"]["balanced_accuracy"]
    assert lo <= r["slice"]["balanced_accuracy"] <= hi
