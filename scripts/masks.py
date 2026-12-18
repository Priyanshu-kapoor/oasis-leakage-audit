"""Rough region labels for every cached 128 px slice: 0 = background, 1 = outer rim of the head (scalp and skull,
approximately), 2 = inner head (mostly brain; at low slices also orbits and facial tissue).

The head mask is the largest connected component of the smoothed image above 12/255, with holes filled; the rim is
the outer `rim_px` pixels of that mask (6 px at 128 px covered the scalp-skull ring on visual checks). This is NOT a
skull-strip; it is a geometric approximation used for the shortcut and masking experiments.

Usage:
    python scripts/masks.py            # -> data/cache/regions_128.npy (uint8, N x 128 x 128)
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.attribution import head_regions  # noqa: E402


def regions(img: np.ndarray, rim_px: int) -> np.ndarray:
    """uint8 label image: 0 background, 1 rim, 2 inner head."""
    head, rim = head_regions(img, rim_px)
    out = np.zeros(img.shape, np.uint8)
    out[head] = 2
    out[rim] = 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--rim-px", type=int, default=6)
    args = ap.parse_args()
    X = np.load(args.cache / "images_128.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(args.cache / "regions_128.npy", mode="w+", dtype=np.uint8, shape=X.shape)
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(X), 4096):
            block = np.asarray(X[i:i + 4096])
            out[i:i + len(block)] = np.stack(list(ex.map(lambda im: regions(im, args.rim_px), block)))
    out.flush()
    print(f"wrote regions for {len(X)} slices in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
