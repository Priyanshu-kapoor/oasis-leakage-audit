"""Run a list of training configs in sequence, skipping any whose run folder already has metrics.json.

Usage:
    python scripts/sweep.py configs/a.yaml configs/b.yaml ...
    python scripts/sweep.py --glob "configs/resnet18_*.yaml"
A crash in one config is logged to results/sweep_errors.log and the sweep moves on, so an interrupted
or partly failed overnight run resumes by re-running the same command.
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import load_config, run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*", type=Path)
    ap.add_argument("--glob", default=None)
    args = ap.parse_args()
    paths = list(args.configs) + ([Path(p) for p in sorted(glob.glob(args.glob))] if args.glob else [])
    if not paths:
        ap.error("no configs given")
    for p in paths:
        cfg = load_config(p)
        done = Path(cfg["results_dir"]) / cfg["run_name"] / "metrics.json"
        if done.exists():
            print(f"skip {cfg['run_name']} (metrics.json exists)")
            continue
        t0 = time.time()
        print(f"=== {cfg['run_name']} ({p})")
        try:
            run(cfg)
            print(f"=== done {cfg['run_name']} in {(time.time() - t0) / 60:.1f} min")
        except Exception:  # keep the sweep going; the error is recorded
            log = Path(cfg["results_dir"]) / "sweep_errors.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {p}\n{traceback.format_exc()}")
            print(f"!!! {cfg['run_name']} failed, see {log}")


if __name__ == "__main__":
    main()
