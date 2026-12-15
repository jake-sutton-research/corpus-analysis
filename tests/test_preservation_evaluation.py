"""Evaluation against the 300 human-scored reviews, in original-behaviour mode."""
from conftest import BASE, run

E = BASE / "eval"


def _printed(code):
    r = run(["-c", code])
    return r


def test_quick_eval_report(requires_data):
    r = _printed("import review_analyser as ra; ra.quick_eval_main()")
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout == (E / "quick_eval_main.txt").read_text(encoding="utf-8")


def test_baseline_vader_report(requires_data):
    r = _printed("import review_analyser as ra; ra.baseline_vader_eval_main()")
    assert r.stdout == (E / "baseline_vader_eval_main.fresh.txt").read_text(encoding="utf-8")


def test_baseline_vader_report_after_custom_analyser(requires_data):
    """Original behaviour (finding B15): the baseline report changes if a CustomVADER was created first."""
    r = _printed("import review_analyser as ra; ra.CustomVADER(*ra.load_lexicon(ra.LEXICON_PATH), ra.load_subject_nouns(ra.SUBJECTS_PATH)); ra.baseline_vader_eval_main()")
    assert r.stdout == (E / "baseline_vader_eval_main.after_custom.txt").read_text(encoding="utf-8")


def test_calibration_function_is_preserved_as_committed():
    """Finding B6: calibration() raises NameError as committed; it is kept unchanged."""
    r = _printed("import review_analyser as ra; ra.calibration()")
    assert r.returncode != 0
    assert r.stderr.strip().splitlines()[-1] == (E / "calibration.lastline.txt").read_text(encoding="utf-8").strip()
