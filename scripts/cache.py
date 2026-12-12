"""Build uint8 image caches (128 and 224 px) and the metadata CSV used by every experiment.

Usage:
    python scripts/cache.py --sizes 128 224
Reads data/index.csv (from audit_data.py) and the raw images; writes
data/cache/images_<size>.npy (N, size, size) uint8 via a memmap, and data/cache/meta.csv.
Row i of every array is row i of meta.csv.

Resizing: each grayscale slice is zero-padded to a square (centred) and then resized with
area-averaging, so the aspect ratio is preserved. Zero padding matches the black background.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_data import find_raw_root, load_demographics  # noqa: E402


def load_square(path: Path, size: int) -> np.ndarray:
    """Read one slice as grayscale, pad to square, resize to (size, size) uint8."""
    with Image.open(path) as im:
        g = im.convert("L")
        w, h = g.size
        s = max(w, h)
        canvas = Image.new("L", (s, s), 0)
        canvas.paste(g, ((s - w) // 2, (s - h) // 2))
        return np.asarray(canvas.resize((size, size), Image.BOX), dtype=np.uint8)


def build_meta(index: pd.DataFrame, demo_path: Path) -> pd.DataFrame:
    """Index + subject demographics (age, sex, CDR, MMSE from the MR1 row of the cross-sectional table)."""
    meta = index.copy()
    if demo_path.exists():
        d = load_demographics(demo_path)
        d = d[d["session"] == "MR1"][["subject_id", "Age", "M/F", "CDR", "MMSE", "eTIV", "nWBV"]]
        d = d.rename(columns={"Age": "age", "M/F": "sex", "CDR": "cdr", "MMSE": "mmse", "eTIV": "etiv", "nWBV": "nwbv"})
        meta = meta.merge(d, on="subject_id", how="left", validate="many_to_one")
    assert (meta["image_id"].to_numpy() == np.arange(len(meta))).all()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--index", type=Path, default=Path("data/index.csv"))
    ap.add_argument("--demo", type=Path, default=Path("data/demographics/oasis_cross-sectional.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 224])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = find_raw_root(args.raw)
    index = pd.read_csv(args.index)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = build_meta(index, args.demo)
    meta.to_csv(args.out / "meta.csv", index=False)
    paths = [root / p for p in index["path"]]
    for size in args.sizes:
        dst = args.out / f"images_{size}.npy"
        t0 = time.time()
        arr = np.lib.format.open_memmap(dst, mode="w+", dtype=np.uint8, shape=(len(paths), size, size))
        chunk = 2048
        with ThreadPoolExecutor(args.workers) as ex:
            for i in range(0, len(paths), chunk):
                arr[i:i + chunk] = np.stack(list(ex.map(lambda p: load_square(p, size), paths[i:i + chunk])))
                print(f"  {size}px: {min(i + chunk, len(paths))}/{len(paths)}", end="\r")
        arr.flush()
        del arr
        print(f"\nwrote {dst} ({len(paths)} x {size} x {size}) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
