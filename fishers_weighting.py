"""Compatibility entry point so that `python fishers_weighting.py` keeps working from the repository root.

The code now lives in `experiments/calibration/fishers_weighting.py` (moved without modification of its logic).
"""
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "experiments/calibration/fishers_weighting.py"), run_name="__main__")
