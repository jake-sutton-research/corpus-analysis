"""Compatibility entry point so that `python stat_tester.py` keeps working from the repository root.

The code now lives in `experiments/exploratory/stat_tester.py` (moved without modification of its logic).
"""
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "experiments/exploratory/stat_tester.py"), run_name="__main__")
