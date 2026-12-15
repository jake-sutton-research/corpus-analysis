"""Compatibility entry point so that `python magnitude_regression.py` keeps working from the repository root.

The code now lives in `experiments/regression/magnitude_regression.py` (moved without modification of its logic).
"""
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "experiments/regression/magnitude_regression.py"), run_name="__main__")
