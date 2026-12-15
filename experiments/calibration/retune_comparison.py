"""Re-tune the analyser parameters and measure agreement with the 300 human scores on reviews the tuner did not see.

Added 15 Dec 2026 (not part of the original repository). Nothing in data/ or results/ is written: the parameter
file that tune() overwrites is redirected to a temporary copy, and all output goes to --out.

What it does, for the behaviour selected by the environment (see corpus_analysis/config.py):
  1. Splits the 300 human-scored reviews into 5 folds (fixed split, the same for every run).
  2. For each fold, runs the repository's own tune() with the settings of its run block
     (multi-objective NSGA-II, proxy-score selection) on the OTHER four folds only, then scores the held-out fold
     with the parameters tune() chose. Pooled, this gives one out-of-fold score per review.
  3. Runs tune() once on all 300 reviews: this is the candidate parameter file.
  4. Scores all 300 reviews with the committed parameter file as the reference.

--space repo  uses the search ranges written in tune().
--space wide  replaces them with wider ranges and lets the intensifier increment (B_INCR) vary independently of the
              attenuator decrement (tune() ties the two). tune() itself is not edited: the ranges are substituted
              where tune() asks Optuna for a value.

    python experiments/calibration/retune_comparison.py --space repo --seed 1 --out /tmp/retune/fixed_repo_s1
    CORPUS_ANALYSIS_DISABLE_FIXES=F1,F2,F3,F4,F17,F18 python experiments/calibration/retune_comparison.py ...
"""
import argparse, contextlib, io, json, os, re, shutil, sys, tempfile, time, warnings
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold

from corpus_analysis import paths
from corpus_analysis.config import fix_enabled
from corpus_analysis.calibration import tuning
from corpus_analysis.sentiment import custom_vader as cv, settings
from corpus_analysis.sentiment.loaders import load_corpus, load_lexicon, load_subject_nouns, strip_gold_separator

SPLIT_SEED = 20261215  # fold assignment; independent of the tuning seed so every run uses the same folds

WIDE = {  # name: (low, high, step)
    "COMPOUND_ALPHA": (0.40, 1.00, 0.01), "NEUTRAL_WEIGHT": (0.05, 0.35, 0.01), "NEGATIVE_WEIGHT": (1.00, 2.00, 0.01),
    "BIAS": (0.00, 0.20, 0.01),
    "POS_TOKEN_SCALAR": (0.5, 2.5, 0.1), "NEG_TOKEN_SCALAR": (0.5, 2.5, 0.1),
    "POS_TOKEN_ADJ": (0.0, 2.0, 0.1), "NEG_TOKEN_ADJ": (0.0, 2.0, 0.1),
    "B_DECR_MAG": (0.0, 1.2, 0.1), "N_SCALAR_MAG": (0.0, 2.4, 0.1), "B_INCR": (0.0, 1.2, 0.1),
    "FIRST_PARAGRAPH_MULT": (1.00, 1.80, 0.01), "LAST_PARAGRAPH_MULT": (1.00, 2.00, 0.01),
    "FIRST_SENT_PARAGRAPH_MULT": (0.80, 1.50, 0.01), "LAST_SENT_PARAGRAPH_MULT": (1.00, 1.80, 0.01),
    "QUOTE_TITLE_BOOST": (0.80, 1.60, 0.01), "QUOTE_PASSAGE_BOOST": (0.30, 1.00, 0.01),
    "QUOTE_WORD_BOOST": (0.60, 1.20, 0.01), "QUOTE_SHORT_BOOST": (0.60, 1.30, 0.01),
    "SUBJECT_BOOST": (1.00, 1.90, 0.01), "ARTIST_BOOST": (1.00, 2.20, 0.01),
}


def load_gold():
    """Texts, human scores in [-1, 1] and name tokens, built exactly as quick_eval_main() builds them."""
    files = sorted(Path(paths.GOLD_TEXTS_DIR).glob("*.txt"))
    by_id = {r["id"].split("::")[0]: r for r in load_corpus(settings.CORPUS_PATH)}
    texts, y, names = [], [], []
    for fn in files:
        hdr, body = fn.read_text(encoding="utf-8").strip().split("\n\n", 1)
        texts.append(strip_gold_separator(body.strip()))
        y.append(float(hdr.split(":", 1)[1].strip()) / 5.0 - 1.0)
        meta = by_id.get(fn.name.split(".txt", 1)[0] + ".txt", {}) if fix_enabled("F17") else {}
        artist, title = meta.get("artist_name", ""), meta.get("title", "")
        parts = fn.name.split("__")
        if not artist and len(parts) >= 2 and " - " in parts[1]:
            artist, title = parts[1].split(" - ", 1)
        names.append({t.lower() for n in (artist, title) if n for t in re.findall(r"\w+", n) if len(t) >= 3})
    return files, texts, np.asarray(y, float), names


def apply_parameter_file(path):
    """Bind the analyser's parameters from a parameter file with the sign conventions of settings.py."""
    d = settings._load_globals(str(path))
    g = vars(cv)
    for k, v in d.items():
        if k in g and isinstance(v, (int, float)):
            g[k] = abs(v)
    g["B_DECR"] = -abs(d["B_DECR"]); g["N_SCALAR"] = -abs(d["N_SCALAR"])
    g["C_INCR"] = abs(d["C_INCR"]) if fix_enabled("F4") else -abs(d["C_INCR"])
    g["TITLECASE_RATIO_THRESHOLD"] = abs(d.get("QUOTE_TITLECASE_RATIO_THRESHOLD", d["TITLECASE_RATIO_THRESHOLD"])
                                         if fix_enabled("F2") else d["TITLECASE_RATIO_THRESHOLD"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", choices=["repo", "wide"], default="repo")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only", default="", help="comma list of jobs to run: full,0,1,... (default all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")

    if a.space == "wide":
        _orig = optuna.trial.Trial.suggest_float
        def _suggest(self, name, low, high, *, step=None, log=False):
            if name in WIDE:
                low, high, step = WIDE[name]
            return _orig(self, name, low, high, step=step, log=log)
        optuna.trial.Trial.suggest_float = _suggest

    files, texts, y, names = load_gold()
    gold_dir, committed = Path(paths.GOLD_TEXTS_DIR).resolve(), Path(settings.GLOBALS_PATH).resolve()
    lex, mods = load_lexicon(settings.LEXICON_PATH); subj = load_subject_nouns(settings.SUBJECTS_PATH)
    nlp = cv.CustomVADER(lex, mods, subj).nlp
    docs = list(nlp.pipe(texts, batch_size=32, n_process=1))

    def score_all(param_file):
        saved = dict(vars(cv))
        try:
            apply_parameter_file(param_file)
            an = cv.CustomVADER(lex, mods, subj, nlp=nlp)
            return [float(an.score_review(d, n)["compound"]) for d, n in zip(docs, names)]
        finally:
            for k in tuning_keys: vars(cv)[k] = saved[k]
    tuning_keys = [k for k in settings._load_globals(str(committed)) if k in vars(cv)] + ["TITLECASE_RATIO_THRESHOLD"]

    bins = np.digitize(y, np.unique(np.quantile(y, np.linspace(0, 1, 7)))[1:-1])
    folds = list(StratifiedKFold(a.folds, shuffle=True, random_state=SPLIT_SEED).split(np.zeros(len(y)), bins))

    def run_tune(train_idx, tag):
        work = Path(tempfile.mkdtemp(prefix="retune_"))
        try:
            (work / "gold").mkdir()
            for i in train_idx:
                os.symlink(gold_dir / files[i].name, work / "gold" / files[i].name)
            pfile = work / "globals.json"; shutil.copy(committed, pfile)
            paths.GOLD_TEXTS_DIR, tuning.GLOBALS_PATH = str(work / "gold"), str(pfile)
            buf = io.StringIO(); t0 = time.time()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                res = tuning.tune(n_splits_outer=5, n_splits_inner=2, nested=False, shuffle=True, random_state=a.seed,
                                  n_trials=a.trials, multi_objective=True, w_tau=1.0, w_rmse=0.25, w_signrecall=0.75,
                                  tie_rate_penalty=0.0, target_pred_std_frac=0.50, var_reg_alpha=0.00, ensemble_top_k=5,
                                  n_quantile_bins=6, min_bin_size=3, y_bins_fallback=(-1.0, -0.25, 0.0, 0.25, 0.50, 1.01))
            (out / f"tune_{tag}.stdout.txt").write_text(buf.getvalue(), encoding="utf-8")
            params = json.loads(pfile.read_text(encoding="utf-8"))
            return {"params": params, "pred": score_all(pfile), "tune_report": res["raw_metrics"], "seconds": time.time() - t0}
        finally:
            paths.GOLD_TEXTS_DIR, tuning.GLOBALS_PATH = str(gold_dir), str(committed)
            shutil.rmtree(work, ignore_errors=True)

    only = set(a.only.split(",")) if a.only else None
    meta = {"space": a.space, "seed": a.seed, "trials": a.trials, "legacy": os.environ.get("CORPUS_ANALYSIS_LEGACY", ""),
            "disabled": os.environ.get("CORPUS_ANALYSIS_DISABLE_FIXES", ""), "files": [f.name for f in files],
            "y": y.tolist(), "folds": [te.tolist() for _, te in folds]}
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "committed.json").write_text(json.dumps({"pred": score_all(committed)}), encoding="utf-8")
    for k, (tr, te) in enumerate(folds):
        if only is None or str(k) in only:
            r = run_tune(tr, f"fold{k}"); r["test_idx"] = te.tolist()
            (out / f"fold{k}.json").write_text(json.dumps(r), encoding="utf-8")
    if only is None or "full" in only:
        (out / "full.json").write_text(json.dumps(run_tune(np.arange(len(y)), "full")), encoding="utf-8")


if __name__ == "__main__":
    main()
