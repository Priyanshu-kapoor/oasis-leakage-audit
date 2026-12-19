"""Kept for the command lines already in the logs: same as scripts/regress_target.py (default target nWBV)."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("regress_target.py")), run_name="__main__")
