"""
RA Review Analysis Runner (Python 3.11)
======================================

Parts
-----
Part A) Spearman correlation between:
  • manual “Score: x.y” in .txt headers (from TXT_DIR)
  • model ‘compound’ in data/processed/ra_sentiment.csv

Part B) Comprehensive analysis on data/processed/ra_sentiment.csv (+ corpus JSON):
  • Collapse “Group” genders into parent genders (FLINTA / Cisgender Man)
  • Build 4 analysis cells: Cisgender Man→Cisgender Man, Cisgender Man→FLINTA, FLINTA→Cisgender Man, FLINTA→FLINTA
  • Descriptives, effect sizes, t/MWU, ANOVA, Tukey (4 groups), trends, OLS (HC3)
  • Distribution tests, threshold analysis with robust odds ratios (+ 95% CI)
  • Saves tidy tables to disk; optional PNG plots

Part C) Advanced figures, saved to outdir/part_C/figs:
  1) 

Quickstart
----------
$ python ra_analysis_runner.py        # or: python -m corpus_analysis.evaluation.runner     --txt-dir data/processed/gold_sampled_regression_texts     --csv data/processed/ra_sentiment.csv     --corpus data/processed/corpus_cache.json     --outdir outputs     --run A B C     --plots

Notes
-----
• Requires: numpy, pandas, scipy, statsmodels, (matplotlib for plots).
• Prints key results and writes CSV/MD tables under --outdir.
• Figures for Part C are written under --outdir/part_C/figs as PNGs.

This module holds the command-line options and orchestration. The analysis code lives in
  corpus_analysis.evaluation.stats_helpers          (effect sizes, intervals, table writer, shared constants)
  corpus_analysis.evaluation.part_a_spearman        (Part A)
  corpus_analysis.evaluation.part_b_group_analysis  (Part B)
  corpus_analysis.visualisation.part_c_figures      (Part C)
All functions were moved from the original ra_analysis_runner.py without modification.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, Optional
from corpus_analysis import paths

from corpus_analysis.evaluation.part_a_spearman import (
    run_part_a,
)
from corpus_analysis.evaluation.part_b_group_analysis import (
    run_part_b,
)
from corpus_analysis.evaluation.stats_helpers import (
    ensure_outdir,
)
from corpus_analysis.visualisation.part_c_figures import (
    run_part_c,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RA Review Analysis Runner")
    p.add_argument("--txt-dir", type=Path, default=Path(paths.GOLD_TEXTS_DIR))
    p.add_argument("--csv", type=Path, default=Path(paths.RA_SENTIMENT_CSV))
    p.add_argument("--corpus", type=Path, default=Path(paths.CORPUS_CACHE_JSON))
    p.add_argument("--outdir", type=Path, default=Path(paths.RESULTS_DIR))
    p.add_argument("--run", nargs="+", choices=["A","B","C"], default=["A","B","C"],
                   help="Which parts to run")
    p.add_argument("--save-tables", action="store_true", default=True,
                   help="(kept for backwards-compat; tables are always saved)")
    p.add_argument("--plots", action="store_true", help="Save basic PNG plots (Part B)")
    p.add_argument("--fig-dpi", type=int, default=160, help="Figure DPI for Part C")
    p.add_argument("--log", default="ERROR", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log).upper(), logging.INFO),
        format="%(levelname)s: %(message)s"
    )
    ensure_outdir(args.outdir)

    if "A" in args.run:
        run_part_a(args)
    if "B" in args.run:
        run_part_b(args)
    if "C" in args.run:
        run_part_c(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
