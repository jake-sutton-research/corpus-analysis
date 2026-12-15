"""The calibration / regression experiments with their default options print exactly what the originals printed
(parameter grids, cross-validation folds, every metric and the chosen parameters). Several minutes each."""
import pytest

from conftest import BASE, run

SCRIPTS = ["fishers_weighting", "magnitude_regression", "error_regression", "tail_regression", "plot_eval_sents_vs_human_scores"]


@pytest.mark.slow
@pytest.mark.parametrize("script", SCRIPTS)
def test_experiment_default_run(script, requires_data):
    r = run([f"{script}.py"])
    assert r.returncode == 0, r.stderr[-2000:]
    printed = "".join(l for l in r.stdout.splitlines(keepends=True) if not l.startswith("[bench]"))  # timing line varies
    assert printed == (BASE / "runs" / f"{script}.default.txt").read_text(encoding="utf-8")
