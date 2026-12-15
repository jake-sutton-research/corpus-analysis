"""Group statistics (Parts A, B, C) and the historical stat_tester, in original-behaviour mode."""
import math

import numpy as np
import pandas as pd
import pytest

from compare import assert_csv_equal, assert_text_equal
from conftest import BASE, run


@pytest.fixture(scope="module")
def runner_out(tmp_path_factory, requires_data):
    out = tmp_path_factory.mktemp("runner")
    r = run(["ra_analysis_runner.py", "--outdir", out, "--run", "A", "B", "C", "--plots"])
    assert r.returncode == 0, r.stderr[-3000:]
    return out, r.stdout


@pytest.fixture(scope="module")
def stat_tester_out(tmp_path_factory, requires_data):
    out = tmp_path_factory.mktemp("stat_tester")
    r = run(["stat_tester.py", "--outdir", out, "--run", "A", "B", "--plots"])
    assert r.returncode == 0, r.stderr[-3000:]
    return out, r.stdout


def _compare_tree(expected_root, actual_root, listing):
    expected_files = [l.strip()[2:] for l in listing.read_text(encoding="utf-8").splitlines() if l.strip()]
    actual_files = sorted(str(p.relative_to(actual_root)) for p in actual_root.rglob("*") if p.is_file())
    assert sorted(expected_files) == actual_files, "set of files written differs"
    for rel in expected_files:
        if rel.endswith(".csv"):
            assert_csv_equal(expected_root / rel, actual_root / rel)
        elif rel.endswith((".md", ".txt")):
            assert_text_equal(expected_root / rel, actual_root / rel)


def test_runner_printed_report(runner_out):
    assert runner_out[1] == (BASE / "runs" / "ra_analysis_runner.ABC.txt").read_text(encoding="utf-8")


def test_runner_tables_and_file_set(runner_out):
    """Every Part A/B/C table (CSV and Markdown) is identical; the same figure files are written."""
    _compare_tree(BASE / "runner_out", runner_out[0], BASE / "runner_out_files.txt")


def test_part_b_reproduces_committed_tables(runner_out):
    """The 11 tables committed by the author under analysis_outputs/part_B are reproduced."""
    from conftest import ROOT
    committed = ROOT / "results" / "original_run" / "part_B"
    names = sorted(p.name for p in committed.glob("*.csv"))
    assert len(names) == 11
    for name in names:
        assert_csv_equal(committed / name, runner_out[0] / "part_B" / name, tol=1e-9)


def test_stat_tester_printed_report_and_tables(stat_tester_out):
    assert stat_tester_out[1] == (BASE / "runs" / "stat_tester.AB.txt").read_text(encoding="utf-8")
    _compare_tree(BASE / "stat_tester_out", stat_tester_out[0], BASE / "stat_tester_out_files.txt")


def test_stat_tester_default_options_fail_as_in_original(tmp_path):
    """Finding B7: in the original, the default `--run C` ends in a NameError."""
    r = run(["stat_tester.py", "--outdir", tmp_path / "o"])
    assert r.returncode != 0
    assert r.stderr.strip().splitlines()[-1] == (BASE / "runs" / "stat_tester.default.lastline.txt").read_text(encoding="utf-8").strip()


# ---- closed-form checks of the statistical helpers (expected values computed independently below) ----

def test_cohens_d_and_hedges_g():
    from corpus_analysis.evaluation.stats_helpers import cohens_d, hedges_g
    x, y = pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([2.0, 4.0, 6.0, 8.0, 10.0])
    pooled = math.sqrt((3 * x.var(ddof=1) + 4 * y.var(ddof=1)) / 7)
    d = (x.mean() - y.mean()) / pooled
    assert cohens_d(x, y) == pytest.approx(d, abs=1e-15)
    assert hedges_g(x, y) == pytest.approx(d * (1 - 3 / (4 * 7 - 1)), abs=1e-15)
    assert math.isnan(cohens_d(pd.Series([1.0]), y))
    assert cohens_d(pd.Series([2.0, 2.0]), pd.Series([2.0, 2.0])) == 0.0


def test_wilson_and_log_odds_ratio_intervals():
    from scipy import stats
    from corpus_analysis.evaluation.stats_helpers import log_or_ci, wilson_ci
    z = stats.norm.ppf(0.975)
    lo, hi = wilson_ci(30, 100)
    p, n = 0.3, 100
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert lo == pytest.approx(centre - half, abs=1e-12) and hi == pytest.approx(centre + half, abs=1e-12)
    log_or, l, h = log_or_ci(10, 20, 30, 40)
    a, b, c, d = 10.5, 20.5, 30.5, 40.5  # +0.5 (Haldane-Anscombe), as in the original
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    assert log_or == pytest.approx(math.log(a * d / (b * c)), abs=1e-12)
    assert (l, h) == pytest.approx((log_or - z * se, log_or + z * se), abs=1e-12)


def test_bootstrap_interval_ecdf_and_gender_simplification():
    from corpus_analysis.evaluation.stats_helpers import bootstrap_ci, ecdf, simplify_gender
    v = np.arange(101, dtype=float)
    assert bootstrap_ci(v) == (2.5, 97.5)
    xs, ys = ecdf(np.array([3.0, 1.0, 2.0]))
    assert list(xs) == [1.0, 2.0, 3.0] and list(ys) == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert [simplify_gender(g) for g in ("FLINTA Group", "Male Group", "Mixed Group", "Unknown Group", "Organisation", None)] == \
           ["FLINTA", "Cisgender Man", "Mixed", "Unknown", "Organisation", "Unknown"]
