"""Run Part C and print every figure title (used by test_fixes.py for F21)."""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "src")
import matplotlib
matplotlib.use("Agg")
from matplotlib.axes import Axes

_orig = Axes.set_title
def _set_title(self, label, *a, **k):
    print("TITLE:", label)
    return _orig(self, label, *a, **k)
Axes.set_title = _set_title

from corpus_analysis.evaluation.runner import main
sys.argv = ["ra_analysis_runner.py", "--outdir", sys.argv[1], "--run", "C"]
main()
