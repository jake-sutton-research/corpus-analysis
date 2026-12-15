"""Parameter handling and tuning, in original-behaviour mode, reproduce the original scripts."""
import shutil

from compare import assert_json_equal, assert_text_equal, load
from conftest import BASE, HARNESS, make_sandbox, normalise_paths, run


def test_parameter_sensitivity(tmp_path, requires_data):
    """Rebinding each tunable name the way tune() does changes scores for exactly the same reviews, by exactly the
    same amounts, as in the original file. Includes the names that have NO effect in the original
    (B_INCR, B_DECR, QUOTE_TITLECASE_RATIO_THRESHOLD: findings B1 and F1)."""
    out = tmp_path / "param_sensitivity.json"
    r = run([HARNESS / "capture_param_sensitivity.py", out])
    assert r.returncode == 0, r.stderr[-2000:]
    assert_json_equal(BASE / "analyser" / "param_sensitivity.json", out)
    assert r.stdout == (BASE / "analyser" / "param_sensitivity.txt").read_text(encoding="utf-8")
    p = load(out)["perturbed"]
    assert p["B_INCR"]["n_docs_changed"] == 0 and p["B_DECR"]["n_docs_changed"] == 0
    assert p["QUOTE_TITLECASE_RATIO_THRESHOLD"]["n_docs_changed"] == 0 and p["TITLECASE_RATIO_THRESHOLD"]["n_docs_changed"] > 0


def test_fixed_seed_tuning_run(tmp_path, requires_data):
    """A 6-trial single-objective tuning run with seed 1 gives the same trials, the same best parameters, the same
    cross-validated metrics, the same printed report and the same parameter file as the original code."""
    box = make_sandbox(tmp_path)
    r = run([HARNESS / "capture_tune.py", tmp_path / "result.json"], cwd=box)
    assert r.returncode == 0, r.stderr[-2000:]
    (tmp_path / "stdout.txt").write_text(normalise_paths(r.stdout), encoding="utf-8")
    assert_json_equal(BASE / "tune" / "result.json", tmp_path / "result.json", drop=("study",))
    assert_text_equal(BASE / "tune" / "stdout.txt", tmp_path / "stdout.txt")
    assert_json_equal(BASE / "tune" / "globals_after_tune.json", box / "data" / "config" / "globals.json")
