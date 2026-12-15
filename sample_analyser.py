"""Compatibility entry point so that `python sample_analyser.py` keeps working from the repository root.

The code now lives in `src/corpus_analysis/annotation/sample_scorer.py` (moved without modification of its logic).
"""
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))

if __name__ == "__main__":
    runpy.run_path(os.path.join(_ROOT, "src/corpus_analysis/annotation/sample_scorer.py"), run_name="__main__")
