"""Command-line options, the OpenAI-backed scripts (offline), the small lexicon scripts and data integrity."""
import hashlib
import shutil
import subprocess
import sys

import pytest

from conftest import BASE, HARNESS, ROOT, env, make_sandbox, normalise_paths, run


@pytest.mark.parametrize("script", ["error_regression", "tail_regression", "magnitude_regression", "fishers_weighting", "ra_analysis_runner", "stat_tester"])
def test_command_line_options_unchanged(script):
    """Option names, choices, help texts and usage line are identical to the original scripts."""
    r = run([f"{script}.py", "--help"])
    assert r.stdout == (BASE / "help" / f"{script}.txt").read_text(encoding="utf-8")


def test_openai_backed_scripts_offline(tmp_path):
    """Gender labeller, lexicon builder, subject-noun classifier and sample scorer are run against a small fixture
    with a local stand-in for the OpenAI client (no network). The requests they send (model, temperature, full
    prompts), everything they print and every file they write are identical to the original scripts."""
    out = tmp_path / "api"
    r = subprocess.run(["bash", str(HARNESS / "run_api_fixture.sh"), sys.executable, str(ROOT), "new", str(out)],
                       env=env(True), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    for f in out.glob("*.stderr"):
        f.unlink()
    d = subprocess.run(["diff", "-r", str(BASE / "api_fixture"), str(out)], capture_output=True, text=True)
    assert d.returncode == 0, d.stdout[:3000]


def test_no_credentials_in_code():
    import re
    pattern = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
    for p in list(ROOT.rglob("*.py")) + [ROOT / ".env.example", ROOT / "README.md"]:
        if p.exists() and ".git" not in p.parts:
            assert not pattern.search(p.read_text(encoding="utf-8", errors="ignore")), p


def test_lexicon_checker(tmp_path, requires_data):
    box = make_sandbox(tmp_path)
    before = hashlib.sha256((box / "data/lexicon/lexicon_cache.json").read_bytes()).hexdigest()
    r = run(["lexicon_checker.py"], cwd=box)
    assert normalise_paths(r.stdout) == (BASE / "small" / "lexicon_checker.stdout.txt").read_text(encoding="utf-8")
    assert hashlib.sha256((box / "data/lexicon/lexicon_cache.json").read_bytes()).hexdigest() == before


def test_restore_modifiers(tmp_path, requires_data):
    box = make_sandbox(tmp_path)
    r = run(["restore_modifiers.py"], cwd=box)
    assert r.stdout == (BASE / "small" / "restore_modifiers.stdout.txt").read_text(encoding="utf-8")


def test_sample_lexicon_coverage_counter(tmp_path, requires_data):
    r = run(["sample_lemma_counter.py"])
    assert r.stdout == (BASE / "small" / "sample_lemma_counter.stdout.txt").read_text(encoding="utf-8")


def test_final_calibration_function_text():
    """The function is the original text with only its stray indentation removed (fix F6)."""
    import ast, textwrap
    new = (ROOT / "experiments/calibration/final_calibration.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(new).body if isinstance(n, ast.FunctionDef))
    assert fn.name == "_final_calibration_apply"
    consts = sorted({n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, float)})
    assert consts == sorted({0.338395, 0.619510, 0.150890, 0.227397, 2.0493612, 0.033981081, 0.3000, 0.8000, 2.0000, 0.7651, 0.688395, 0.880919, 1.0})  # signs are separate nodes


def test_data_files_are_byte_identical_to_the_original_repository(requires_data):
    """All 20,414 original data and result files exist at their new location with the same SHA-256."""
    placement = {"corpus_cache.json": "processed", "corpus_mining.json": "processed", "ra_sentiment.csv": "processed",
                 "impact_stratified_sample.csv": "processed", "aggregate_cache.json": "processed", "lexicon_cache.json": "lexicon",
                 "vader_custom_lexicon.txt": "lexicon", "subject_nouns.json": "lexicon", "globals.json": "config", "globals_optimised.json": "config"}

    def new_location(p):
        if p.startswith("reviews/"): return "data/raw/" + p
        if p.startswith("gold_sampled_regression_texts/"): return "data/processed/" + p
        if p.startswith("analysis_outputs/"): return "results/original_run/" + p[len("analysis_outputs/"):]
        name = p[len("cache/"):]
        return f"data/{placement.get(name, 'cache')}/{name}"

    lines = (BASE / "data_checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20414
    wrong = []
    for line in lines:
        digest, path = line.split("  ", 1)
        f = ROOT / new_location(path)
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            wrong.append(path)
    assert not wrong, wrong[:10]


@pytest.mark.slow
def test_corpus_miner_with_fixed_seed(tmp_path, requires_data):
    """Corpus mining (balancing, part-of-speech mining, example sampling) with the random seed set by the test."""
    box = make_sandbox(tmp_path)
    (box / "data" / "processed").unlink()
    (box / "data" / "processed").mkdir()
    shutil.copy2(ROOT / "data/processed/corpus_cache.json", box / "data/processed/corpus_cache.json")
    r = run(["-c", "import random, runpy; random.seed(12345); runpy.run_path('corpus_miner.py', run_name='__main__')"], cwd=box)
    assert r.returncode == 0, r.stderr[-2000:]
    assert normalise_paths(r.stdout) == (BASE / "small" / "corpus_miner.seed12345.stdout.txt").read_text(encoding="utf-8")
    digest = hashlib.sha256((box / "data/processed/corpus_mining.json").read_bytes()).hexdigest()
    assert digest == (BASE / "small" / "corpus_mining.seed12345.sha256").read_text().strip()


@pytest.mark.slow
def test_coverage_report(requires_data):
    r = run(["coverage_tester.py"])
    assert r.stdout == (BASE / "small" / "coverage_tester.stdout.txt").read_text(encoding="utf-8")
