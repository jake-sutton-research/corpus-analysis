"""Shared test set-up.

The preservation tests run the reorganised code with CORPUS_ANALYSIS_LEGACY=1 (all corrections off) and compare
its outputs with tests/baselines/original/, which were captured from the ORIGINAL, unmodified scripts
(commit fe9954de) under the package versions in tests/baselines/original/environment_freeze.txt.

Do not regenerate the baselines from the reorganised code: they are the record of the original behaviour.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tests" / "harness"
BASE = ROOT / "tests" / "baselines" / "original"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(ROOT / "src"))

GOLD_DIR = "data/processed/gold_sampled_regression_texts"

# new location -> name used by the original scripts (their printed output mentions file names)
_PATH_MAP = [
    ("data/config/globals.json", "cache/globals.json"),
    ("data/lexicon/", "cache/"),
    ("data/processed/gold_sampled_regression_texts", "gold_sampled_regression_texts"),
    ("data/processed/sampled_regression_texts", "sampled_regression_texts"),
    ("data/processed/", "cache/"),
    ("data/cache/", "cache/"),
]


def normalise_paths(text: str) -> str:
    for new, old in _PATH_MAP:
        text = text.replace(new, old)
    return text


def env(legacy=True, **extra):
    e = dict(os.environ)
    e.update({"MPLBACKEND": "Agg", "PYTHONHASHSEED": "0", "GOLD_DIR": GOLD_DIR,
              "ANALYSER_PARAM_MODULE": "corpus_analysis.sentiment.custom_vader"})
    e.pop("CORPUS_ANALYSIS_DISABLE_FIXES", None)
    if legacy:
        e["CORPUS_ANALYSIS_LEGACY"] = "1"
    else:
        e.pop("CORPUS_ANALYSIS_LEGACY", None)
    e.update(extra)
    return e


def run(args, legacy=True, cwd=ROOT, check=False, **extra_env):
    """Run a command with the project's interpreter; returns CompletedProcess (stdout/stderr as text)."""
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env(legacy, **extra_env),
                          capture_output=True, text=True, check=check)


def make_sandbox(tmp: Path) -> Path:
    """A throw-away copy of the code with links to the data, plus its OWN copy of every file that code can
    overwrite (parameter file, lexicon), so tests never modify the repository's data."""
    box = tmp / "box"
    box.mkdir()
    for item in ROOT.iterdir():
        if item.name in {"data", "results", ".git", "tests", "docs", "notebooks", ".pytest_cache"}:
            continue
        (shutil.copytree if item.is_dir() else shutil.copy2)(item, box / item.name)
    for sub in ("raw", "processed", "cache"):
        (box / "data" / sub).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ROOT / "data" / sub, box / "data" / sub)
    shutil.copytree(ROOT / "data" / "config", box / "data" / "config")
    shutil.copytree(ROOT / "data" / "lexicon", box / "data" / "lexicon")
    return box


def strip_progress(text: str) -> str:
    return "\n".join(l for l in text.splitlines() if not re.match(r"^(Tokenization|Sampling strata)", l))


@pytest.fixture(scope="session")
def requires_data():
    if not (ROOT / GOLD_DIR).is_dir() or not (ROOT / "data/processed/corpus_cache.json").exists():
        pytest.skip("full data set not present")


@pytest.fixture(scope="session")
def legacy_analyser(tmp_path_factory, requires_data):
    """Outputs of the analyser in original-behaviour mode (one run shared by all analyser tests)."""
    out = tmp_path_factory.mktemp("legacy_analyser")
    r = run([HARNESS / "capture_vader_standard.py", out / "vader_standard_fresh.json"])
    assert r.returncode == 0, r.stderr[-2000:]
    r = run([HARNESS / "capture_analyser.py", out])
    assert r.returncode == 0, r.stderr[-2000:]
    return out


@pytest.fixture(scope="session")
def fixed_analyser(tmp_path_factory, requires_data):
    """Outputs of the analyser with all corrections on (the default)."""
    out = tmp_path_factory.mktemp("fixed_analyser")
    r = run([HARNESS / "capture_analyser.py", out], legacy=False)
    assert r.returncode == 0, r.stderr[-2000:]
    return out
