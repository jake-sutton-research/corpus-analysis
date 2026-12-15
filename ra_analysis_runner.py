"""Compatibility entry point so that `python ra_analysis_runner.py ...` keeps working from the repository root.

The code was split, without modification of any function, into:
  src/corpus_analysis/evaluation/stats_helpers.py
  src/corpus_analysis/evaluation/part_a_spearman.py
  src/corpus_analysis/evaluation/part_b_group_analysis.py
  src/corpus_analysis/visualisation/part_c_figures.py
  src/corpus_analysis/evaluation/runner.py
Every public name of the original file can still be imported from here.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from corpus_analysis.evaluation.stats_helpers import *  # noqa: E402,F401,F403
from corpus_analysis.evaluation.part_a_spearman import *  # noqa: E402,F401,F403
from corpus_analysis.evaluation.part_b_group_analysis import *  # noqa: E402,F401,F403
from corpus_analysis.visualisation.part_c_figures import *  # noqa: E402,F401,F403
from corpus_analysis.evaluation.runner import build_parser, main  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(main())
