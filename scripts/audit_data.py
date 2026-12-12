"""Measure the dataset instead of assuming it.

Usage:
    python scripts/audit_data.py --raw data/raw --demo data/demographics/oasis_cross-sectional.csv
Writes data/index.csv (one row per image) and results/data_audit.md.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.parse import CLASS_CDR, CLASS_NAMES, build_index  # noqa: E402


def find_raw_root(raw: Path) -> Path:
    """The Kaggle zip may contain a top-level folder; return the folder holding the class folders."""
    for cand in [raw, *sorted(p for p in raw.rglob("*") if p.is_dir())]:
        subs = {p.name.lower() for p in cand.iterdir() if p.is_dir()}
        if "non demented" in subs:
            return cand
    raise FileNotFoundError(f"could not find class folders under {raw}")


def load_demographics(path: Path) -> pd.DataFrame:
    """OASIS-1 cross-sectional table, one row per session (ID = OAS1_xxxx_MRk)."""
    d = pd.read_csv(path)
    d["subject_id"] = d["ID"].str.slice(0, 9)
    d["session"] = d["ID"].str.slice(10)
    return d


def md_table(df: pd.DataFrame) -> str:
    """DataFrame -> markdown table without extra dependencies."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--demo", type=Path, default=Path("data/demographics/oasis_cross-sectional.csv"))
    ap.add_argument("--index-out", type=Path, default=Path("data/index.csv"))
    ap.add_argument("--report", type=Path, default=Path("results/data_audit.md"))
    args = ap.parse_args()

    root = find_raw_root(args.raw)
    df = build_index(root)  # raises on any unparseable image filename
    df.to_csv(args.index_out, index=False)
    L: list[str] = [f"# Data audit\n\nRaw root: `{root.as_posix()}`. Every image filename parsed (parser raises otherwise).\n"]

    # images and subjects per class
    t = df.groupby("cdr_class").agg(images=("image_id", "size"), subjects=("subject_id", "nunique"),
                                    scans=("scan_id", "nunique"), sessions=("session", lambda s: sorted(set(s))))
    t.insert(0, "class", [CLASS_NAMES[i] for i in t.index])
    t.loc["total"] = ["total", len(df), df["subject_id"].nunique(), df["scan_id"].nunique(), sorted(df["session"].unique())]
    L += ["## Images, subjects, scans per class\n", md_table(t.reset_index(drop=True)), ""]

    # label consistency per subject
    ncls = df.groupby("subject_id")["cdr_class"].nunique()
    L.append(f"Subjects with more than one class label: **{int((ncls > 1).sum())}**\n")

    # scans and sessions per subject
    sps = df.groupby("subject_id")["scan_id"].nunique()
    ses = df.groupby("subject_id")["session"].nunique()
    L += ["## Scans per subject\n", md_table(sps.value_counts().sort_index().rename_axis("scans").reset_index(name="subjects")), ""]
    L += ["## Sessions per subject\n", md_table(ses.value_counts().sort_index().rename_axis("sessions").reset_index(name="subjects")), ""]
    L.append("mpr numbers present: " + str(sorted(int(v) for v in df["scan"].unique())) + "\n")
    two = ses[ses > 1].index.tolist()
    if two:
        L.append(f"Subjects with >1 session ({len(two)}): {', '.join(two[:20])}{' ...' if len(two) > 20 else ''}\n")

    # slices per scan and slice index range
    spsc = df.groupby("scan_id")["slice_index"].agg(["count", "min", "max"])
    L += ["## Slices\n",
          f"Slice index range overall: {df['slice_index'].min()} .. {df['slice_index'].max()}  ",
          f"Slices per scan: min {spsc['count'].min()}, median {int(spsc['count'].median())}, max {spsc['count'].max()}  ",
          f"Per-scan (min,max) slice index combinations: {dict(Counter(zip(spsc['min'], spsc['max'])).most_common(5))}  ",
          f"Scans whose slice indices are not contiguous: {int((spsc['max'] - spsc['min'] + 1 != spsc['count']).sum())}\n"]

    # image size and mode: every file header (cheap, PIL opens lazily)
    sizes, modes = Counter(), Counter()
    for p in df["path"]:
        with Image.open(root / p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
    L += ["## Image size and mode (all files)\n", f"Sizes (W,H): {dict(sizes)}  ", f"Modes: {dict(modes)}\n"]
    # pixel statistics on a sample
    rng = np.random.default_rng(0)
    samp = df.sample(min(500, len(df)), random_state=0)
    arrs = [np.asarray(Image.open(root / p)) for p in samp["path"]]
    a = np.stack([x if x.ndim == 2 else x[..., 0] for x in arrs]).astype(float)
    rgb_equal = all(x.ndim == 2 or (np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2])) for x in arrs)
    L += [f"Pixel stats on 500 random images: min {a.min():.0f}, max {a.max():.0f}, mean {a.mean():.1f}, "
          f"fraction of zero pixels {np.mean(a == 0):.3f}; channels identical (if RGB): {rgb_equal}\n"]
    del rng

    # demographics
    if args.demo.exists():
        demo = load_demographics(args.demo)
        subj = df.groupby("subject_id").agg(cdr_class=("cdr_class", "first")).reset_index()
        mr1 = demo[demo["session"] == "MR1"][["subject_id", "Age", "M/F", "CDR", "MMSE"]]
        j = subj.merge(mr1, on="subject_id", how="left")
        L += ["## Demographics join (oasis_cross-sectional.csv, MR1 rows)\n",
              f"Subjects matched: {int(j['Age'].notna().sum())} / {len(j)}\n"]
        j["class_cdr"] = j["cdr_class"].map(CLASS_CDR)
        agree = (j["CDR"] == j["class_cdr"])
        L.append(f"Folder class agrees with table CDR for {int(agree.sum())} / {int(j['CDR'].notna().sum())} subjects with a CDR value\n")
        mism = j[j["CDR"].notna() & ~agree]
        if len(mism):
            L += ["Mismatches:\n", md_table(mism[["subject_id", "cdr_class", "CDR"]].head(20)), ""]
        L.append(f"Non Demented subjects with missing CDR in the table (typically young controls): "
                 f"{int(((j['cdr_class'] == 0) & j['CDR'].isna()).sum())}\n")
        ag = j.groupby("cdr_class")["Age"].agg(["count", "min", "median", "max"])
        ag["n_age_ge_60"] = j[j["Age"] >= 60].groupby("cdr_class").size()
        ag.insert(0, "class", [CLASS_NAMES[i] for i in ag.index])
        L += ["### Age per class (subjects)\n", md_table(ag.reset_index(drop=True).fillna(0)), ""]
        j.to_csv(args.index_out.parent / "subjects_demographics.csv", index=False)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(L)
    args.report.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
