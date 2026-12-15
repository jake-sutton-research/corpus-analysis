"""Behaviour of the corrected code (the default, CORPUS_ANALYSIS_LEGACY unset). See docs/fixes.md.

These tests assert what each correction is meant to achieve. They do not compare against the original outputs,
because the corrections change scores on purpose; the original outputs are covered by the preservation tests."""
import pytest

from compare import assert_csv_equal, load
from conftest import BASE, ROOT, run


def _sentence(path, text, variant="no_names"):
    row = next(r for r in load(path)["sentences"] if r["input"] == text and r["variant"] == variant)
    return row["sentences"][0]["scores"]


def test_f1_negation_now_reverses_polarity(fixed_analyser, legacy_analyser):
    f, o = fixed_analyser / "fixtures_custom.json", legacy_analyser / "fixtures_custom.json"
    plain = _sentence(f, "This is a brilliant record.")
    assert plain["pos"] > 0 and plain["neg"] == 0
    for text in ("This is not a brilliant record.", "This isn't a brilliant record."):
        assert _sentence(o, text)["neg"] == 0 and _sentence(o, text)["pos"] > 0      # original: negation ignored
        assert _sentence(f, text)["neg"] > 0 and _sentence(f, text)["pos"] == 0      # corrected
    assert _sentence(o, "The album never feels dull.")["neg"] > 0
    assert _sentence(f, "The album never feels dull.")["pos"] > 0 and _sentence(f, "The album never feels dull.")["neg"] == 0


def test_f1_intensifiers_and_attenuators_now_change_strength(fixed_analyser, legacy_analyser):
    f, o = fixed_analyser / "fixtures_custom.json", legacy_analyser / "fixtures_custom.json"
    assert _sentence(o, "This is an extremely dull record.")["neg"] == _sentence(o, "This is a slightly dull record.")["neg"]
    assert _sentence(f, "This is an extremely dull record.")["neg"] > _sentence(f, "This is a slightly dull record.")["neg"]
    assert _sentence(f, "This is a very brilliant record.")["pos"] >= _sentence(o, "This is a very brilliant record.")["pos"]


def test_f2_tuned_titlecase_threshold_is_used(fixed_analyser, legacy_analyser):
    stored = load(ROOT / "data/config/globals.json")["QUOTE_TITLECASE_RATIO_THRESHOLD"]
    assert load(legacy_analyser / "params_effective.json")["TITLECASE_RATIO_THRESHOLD"] == 0.6   # built-in default
    assert load(fixed_analyser / "params_effective.json")["TITLECASE_RATIO_THRESHOLD"] == stored == 0.3


def test_f3_name_matching_ignores_case(fixed_analyser, legacy_analyser):
    differs = lambda d: sum(1 for v in d.values() if v["review_evalstyle_names"]["compound"] != v["review_mainstyle_names"]["compound"])
    assert differs(load(legacy_analyser / "gold_300_custom.json")) == 259
    assert differs(load(fixed_analyser / "gold_300_custom.json")) == 0


def test_f4_capitalisation_increment_is_not_negative(fixed_analyser):
    assert load(fixed_analyser / "params_effective.json")["C_INCR"] >= 0


def test_f8_miner_reads_the_folder_the_labeller_writes():
    r = run(["-c", "import sys; sys.path.insert(0,'src'); from corpus_analysis import paths; print(paths.GENDERED_REVIEWS_DIR_MINER == paths.GENDERED_REVIEWS_DIR_LABELLER)"], legacy=False)
    assert r.stdout.strip() == "True"


def test_f12_baseline_is_independent_of_call_order(requires_data):
    fresh = run(["-c", "import review_analyser as ra; ra.baseline_vader_eval_main()"], legacy=False).stdout
    after = run(["-c", "import review_analyser as ra; ra.CustomVADER(*ra.load_lexicon(ra.LEXICON_PATH), ra.load_subject_nouns(ra.SUBJECTS_PATH)); ra.baseline_vader_eval_main()"], legacy=False).stdout
    assert fresh == after == (BASE / "eval" / "baseline_vader_eval_main.fresh.txt").read_text(encoding="utf-8")


def test_f7_stat_tester_default_options_run(tmp_path, requires_data):
    r = run(["stat_tester.py", "--outdir", tmp_path / "o"], legacy=False)
    assert r.returncode == 0, r.stderr[-1500:]
    assert (tmp_path / "o" / "part_B" / "odds_ratios.csv").exists()


def test_f16_and_statistics_unchanged_by_the_fixes(tmp_path, requires_data):
    """With corrections on, Parts A-C still run, the statistics tables are identical to the original run (the fixes do
    not touch any statistical code; the input score file is the committed one), and no figure is named *.png.png."""
    r = run(["ra_analysis_runner.py", "--outdir", tmp_path, "--run", "A", "B", "C"], legacy=False)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout == (BASE / "runs" / "ra_analysis_runner.ABC.txt").read_text(encoding="utf-8")
    for csv_file in sorted((BASE / "runner_out" / "part_B").glob("*.csv")):
        assert_csv_equal(csv_file, tmp_path / "part_B" / csv_file.name)
    figs = sorted(p.name for p in (tmp_path / "part_C" / "figs").glob("*"))
    assert len(figs) == 26 and not [f for f in figs if f.endswith(".png.png")]


def test_legacy_switch_can_disable_a_single_fix(tmp_path, requires_data):
    """CORPUS_ANALYSIS_DISABLE_FIXES=F1,F2,F3,F4 gives the original scores back while other corrections stay on."""
    from conftest import HARNESS
    r = run([HARNESS / "capture_analyser.py", tmp_path], legacy=False, CORPUS_ANALYSIS_DISABLE_FIXES="F1,F2,F3,F4")
    assert r.returncode == 0, r.stderr[-1500:]
    exp, act = load(BASE / "analyser" / "gold_300_custom.json"), load(tmp_path / "gold_300_custom.json")
    assert all(exp[k]["review_evalstyle_names"] == act[k]["review_evalstyle_names"] for k in exp)


def test_f17_tuner_receives_artist_and_title_names(tmp_path, requires_data):
    """The original tune() never matched a scored review to its artist/title, so it tuned without the name boost
    that corpus scoring applies. Corrected: every review is scored with its names during tuning."""
    from conftest import HARNESS, make_sandbox
    box = make_sandbox(tmp_path)
    fixed = run([HARNESS / "capture_tune_names.py"], legacy=False, cwd=box)
    assert fixed.returncode == 0, fixed.stderr[-1500:]
    assert "WITH_NAMES=300 OF=300" in fixed.stdout
    orig = run([HARNESS / "capture_tune_names.py"], legacy=False, cwd=box, CORPUS_ANALYSIS_DISABLE_FIXES="F17")
    assert "WITH_NAMES=0 OF=300" in orig.stdout


def test_f19_calibration_runs_with_its_inputs_supplied():
    """calibration() raised NameError as committed (its two inputs were never defined). Corrected: it runs on the
    analyser's scores and the human scores for the 300 scored reviews; with the correction off the NameError returns."""
    fixed = run(["-c", "import review_analyser as ra; ra.calibration()"], legacy=False, MPLBACKEND="Agg")
    assert fixed.returncode == 0, fixed.stderr[-1500:]
    assert "Final calibration mapping f(|r|): piecewise cubic with 3 intervals" in fixed.stdout
    off = run(["-c", "import review_analyser as ra; ra.calibration()"], legacy=False, MPLBACKEND="Agg",
              CORPUS_ANALYSIS_DISABLE_FIXES="F19")
    assert off.stderr.strip().splitlines()[-1] == "NameError: name 'compounds' is not defined"


def test_f20_seed_is_opt_in(monkeypatch):
    """Scraper and miner sampling is unseeded unless CORPUS_ANALYSIS_SEED is set; with it, draws repeat."""
    import random
    from corpus_analysis.utils.seed import seed_from_env
    monkeypatch.delenv("CORPUS_ANALYSIS_SEED", raising=False)
    assert seed_from_env() is None
    monkeypatch.setenv("CORPUS_ANALYSIS_SEED", "7")
    assert seed_from_env() == 7
    a = random.sample(range(1000), 5)
    seed_from_env()
    assert random.sample(range(1000), 5) == a


def test_f21_part_c_uses_part_b_definition_of_favourable(tmp_path, requires_data):
    """Owner's decision (15 Dec 2026): the figures use the tables' rule, compound > the calculated cut-off.
    With the correction off, Part C uses compound >= the fixed 0.1137 as in the original."""
    from conftest import HARNESS
    on = run([HARNESS / "capture_part_c_titles.py", tmp_path / "on"], legacy=False, MPLBACKEND="Agg")
    assert on.returncode == 0, on.stderr[-1500:]
    assert "TITLE: Model-based Pr(compound > 0.1137)" in on.stdout
    off = run([HARNESS / "capture_part_c_titles.py", tmp_path / "off"], legacy=False, MPLBACKEND="Agg",
              CORPUS_ANALYSIS_DISABLE_FIXES="F21")
    assert "TITLE: Model-based Pr(compound ≥ 0.1137)" in off.stdout
