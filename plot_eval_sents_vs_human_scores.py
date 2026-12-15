"""Compatibility entry point so that `python plot_eval_sents_vs_human_scores.py` keeps working from the repository root.

The code now lives in `experiments/calibration/eval_sents_bias_families.py` (moved without modification of its logic).
"""
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "experiments/calibration/eval_sents_bias_families.py"), run_name="__main__")
