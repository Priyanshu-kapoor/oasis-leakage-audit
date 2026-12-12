"""Parse the Kaggle OASIS image filenames and define the class/task label maps.

Filename pattern (checked against the Kaggle file listing; audit_data.py verifies every file):
    Data/<class folder>/OAS1_<4 digits>_MR<session>_mpr-<scan>_<slice>.jpg
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FILENAME_RE = re.compile(r"^(OAS1_\d{4})_(MR\d)_mpr-(\d+)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

# Canonical ordinal class index (CDR order). Keys are normalised folder names.
CLASS_INDEX = {
    "non demented": 0,
    "very mild dementia": 1,
    "mild dementia": 2,
    "moderate dementia": 3,
}
CLASS_NAMES = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
# Nominal CDR of each class, used only to cross-check against the demographics table.
CLASS_CDR = {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.0}

TASKS = {
    # task -> (mapping from canonical class 0..3 to task label, task class names)
    "binary": ([0, 1, 1, 1], ["CDR 0", "CDR >= 0.5"]),
    "3class": ([0, 1, 2, 2], ["CDR 0", "CDR 0.5", "CDR >= 1"]),
    "4class": ([0, 1, 2, 3], CLASS_NAMES),
}


def normalise_class(folder: str) -> int:
    """Map a class folder name to the canonical index, failing loudly on anything unexpected."""
    key = " ".join(folder.replace("_", " ").lower().split())
    if key not in CLASS_INDEX:
        raise ValueError(f"unknown class folder {folder!r}")
    return CLASS_INDEX[key]


def parse_filename(path: str | Path) -> dict:
    """Return subject_id, session, scan, slice_index, cdr_class for one image path. Raises on mismatch."""
    p = Path(path)
    m = FILENAME_RE.match(p.name)
    if m is None:
        raise ValueError(f"filename does not match the expected pattern: {p.name!r}")
    subject, session, scan, sl, _ = m.groups()
    subject = subject.upper()
    session = session.upper()
    return {
        "subject_id": subject,
        "session": session,
        "scan": int(scan),
        "scan_id": f"{subject}_{session}_mpr-{int(scan)}",
        "slice_index": int(sl),
        "cdr_class": normalise_class(p.parent.name),
        "class_folder": p.parent.name,
    }


def build_index(raw_root: Path) -> pd.DataFrame:
    """Walk raw_root, parse every image file. Any non-matching image file raises."""
    exts = {".jpg", ".jpeg", ".png"}
    files = sorted(p for p in Path(raw_root).rglob("*") if p.is_file())
    rows, other = [], []
    for p in files:
        if p.suffix.lower() not in exts:
            other.append(p)
            continue
        r = parse_filename(p)
        r["path"] = str(p.relative_to(raw_root).as_posix())
        rows.append(r)
    if not rows:
        raise FileNotFoundError(f"no images under {raw_root}")
    if other:
        print(f"note: {len(other)} non-image files ignored, e.g. {other[:3]}")
    df = pd.DataFrame(rows)
    df.insert(0, "image_id", np.arange(len(df)))
    return df


def task_labels(cdr_class: np.ndarray, task: str) -> np.ndarray:
    """Map canonical classes (0..3) to labels of the chosen task."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task}; choose from {list(TASKS)}")
    return np.asarray(TASKS[task][0])[np.asarray(cdr_class, dtype=int)]


def task_class_names(task: str) -> list[str]:
    """Human-readable class names of a task."""
    return list(TASKS[task][1])
