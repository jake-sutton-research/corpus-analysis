"""Behaviour switches between the corrected code (default) and the original behaviour.

During the restructuring a number of defects were found in the original scripts (docs/findings.md).
They were first preserved exactly, then corrected at the owner's request (docs/fixes.md lists F1-F16).
Every correction is guarded by a switch, so the committed research outputs
(data/processed/ra_sentiment.csv, results/original_run/) stay reproducible:

    CORPUS_ANALYSIS_LEGACY=1            turn ALL corrections off (original behaviour, bit for bit)
    CORPUS_ANALYSIS_DISABLE_FIXES=F1,F3 turn selected corrections off, keep the rest

Examples (run from the repository root):
    python -m corpus_analysis.evaluation.quick_eval                                 # corrected
    CORPUS_ANALYSIS_LEGACY=1 python -m corpus_analysis.evaluation.quick_eval        # original
    CORPUS_ANALYSIS_DISABLE_FIXES=F1 python -m corpus_analysis.evaluation.quick_eval

The preservation tests in tests/ run with CORPUS_ANALYSIS_LEGACY=1 and compare against outputs captured
from the original, unmodified scripts.
"""
import os

LEGACY_BEHAVIOUR = os.environ.get("CORPUS_ANALYSIS_LEGACY", "0") == "1"
_DISABLED = {x.strip().upper() for x in os.environ.get("CORPUS_ANALYSIS_DISABLE_FIXES", "").split(",") if x.strip()}


def fix_enabled(code: str) -> bool:
    """True when correction `code` (for example "F1") is active."""
    return (not LEGACY_BEHAVIOUR) and code.upper() not in _DISABLED
