"""Optuna tuning of the analyser parameters (multi-objective NSGA-II or single-objective TPE).

tune() and the run block are moved from review_analyser.py. ONE necessary change (docs/migration_guide.md, U3):
the original changed parameters through its own module namespace (the built-in `globals` function) because
the analyser lived in the same file. The analyser now lives in corpus_analysis.sentiment.custom_vader, so those
five calls are replaced by `vars(_custom_vader)`, which is that module's namespace. Nothing else differs.

Running this module (or `python review_analyser.py`) starts the 200-trial tuning run exactly as the original
file did, OVERWRITES data/config/globals.json, then runs quick_eval_main().
"""

from corpus_analysis import paths

from corpus_analysis.evaluation.quick_eval import (
    quick_eval_main,
)
from corpus_analysis.sentiment.custom_vader import (
    CustomVADER,
)
from corpus_analysis.sentiment.loaders import (
    load_corpus,
    load_lexicon,
    load_subject_nouns,
    strip_gold_separator,
)
from corpus_analysis.sentiment.settings import (
    CORPUS_PATH,
    GLOBALS_PATH,
    LEXICON_PATH,
    SUBJECTS_PATH,
)
from corpus_analysis.config import fix_enabled
from corpus_analysis.sentiment import custom_vader as _custom_vader  # the module whose parameter names tune() rebinds


def tune(
    # CV & data
    n_splits_outer: int = 5,
    n_splits_inner: int = 3,           # used if nested=True
    nested: bool = False,              # keep False unless you add inner tuning
    shuffle: bool = True,
    random_state: int = 82332,

    # Optuna
    n_trials: int = 120,
    multi_objective: bool = True,      # τ-b ↑, SignRecall ↑, RMSE ↓

    # Scalarized objective (used if multi_objective=False)
    w_tau: float = 1.0,
    w_rmse: float = 0.15,
    w_signrecall: float = 0.10,
    tie_rate_penalty: float = 0.02,    # gentle penalty if tie-rate > 0.20
    target_pred_std_frac: float = 0.50, # encourage using some variance
    var_reg_alpha: float = 0.01,

    # Ensemble
    ensemble_top_k: int = 5,

    # Quantile binning controls
    n_quantile_bins: int = 6,
    min_bin_size: int = 3,

    # Fallback fixed bins if quantiles degenerate
    y_bins_fallback: tuple = (-1.0, -0.25, 0.0, 0.25, 0.50, 1.01),
):
    """
    Global tuning for CustomVADER (NO calibration in this function).

    • Parameters are written to module-level globals (no kwargs into CustomVADER)
    • Single-threaded spaCy (n_process=1)
    • StratifiedKFold on quantile bins (handles skew, stable folds)
    • Multi-objective Optuna: maximize Kendall τ-b & Signselfclose_reall, minimize RMSE
    • Top-K ensemble for robust evaluation (averaged predictions)
    • Variance & tie-rate regularizers to avoid collapse
    • Saves Top-1 parameter set to GLOBALS_PATH (merged onto existing)
    """
    import gc, json, re, warnings, math, random
    from pathlib import Path
    import numpy as np
    from scipy.stats import spearmanr, kendalltau, pearsonr
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import optuna

    # ── Determinism ────────────────────────────────────────────────────────
    np.random.seed(random_state)
    random.seed(random_state)

    # ── Load existing globals for base / merge ────────────────────────────
    try:
        with open(GLOBALS_PATH, encoding="utf-8") as f:
            base_globals = json.load(f)
    except FileNotFoundError:
        base_globals = {}  # or call _load_globals if you have it

    # keys we manage (as module-level globals)
    PARAM_KEYS = [
        "COMPOUND_ALPHA", "NEGATIVE_WEIGHT", "NEUTRAL_WEIGHT", "BIAS",
        "NEG_TOKEN_SCALAR", "POS_TOKEN_SCALAR", "NEG_TOKEN_ADJ", "POS_TOKEN_ADJ",
        "B_INCR", "B_DECR", "C_INCR", "N_SCALAR",
        "FIRST_PARAGRAPH_MULT", "LAST_PARAGRAPH_MULT", "FIRST_SENT_PARAGRAPH_MULT", "LAST_SENT_PARAGRAPH_MULT",
        "QUOTE_WORD_BOOST", "QUOTE_SHORT_BOOST", "QUOTE_PASSAGE_BOOST",
        "QUOTE_TITLE_BOOST", "ARTIST_BOOST", "SUBJECT_BOOST",
        "QUOTE_TITLE_LEN_MIN", "QUOTE_TITLE_LEN_MAX",
        "QUOTE_TITLECASE_RATIO_THRESHOLD"
    ]

    # ── Helpers to apply/restore module globals cleanly ────────────────────
    def _apply_globals(param_overrides: dict):
        prev = {}
        g = vars(_custom_vader)
        for k, v in param_overrides.items():
            prev[k] = g.get(k, None)
            g[k] = v
        if fix_enabled("F2"):
            # FIX F2: the analyser reads TITLECASE_RATIO_THRESHOLD; tune() only set QUOTE_TITLECASE_RATIO_THRESHOLD,
            # so trying different values had no effect on scores.
            if "QUOTE_TITLECASE_RATIO_THRESHOLD" in param_overrides:
                prev.setdefault("TITLECASE_RATIO_THRESHOLD", g.get("TITLECASE_RATIO_THRESHOLD", None))
                g["TITLECASE_RATIO_THRESHOLD"] = param_overrides["QUOTE_TITLECASE_RATIO_THRESHOLD"]
        if fix_enabled("F1"):
            # FIX F1 follow-up: the search ties B_INCR to B_DECR (a negative number). That was harmless while
            # intensifiers were inert; now the intensifier increment must be positive, as the loader makes it.
            if "B_INCR" in param_overrides:
                g["B_INCR"] = abs(param_overrides["B_INCR"])
        return prev

    def _restore_globals(prev: dict):
        g = vars(_custom_vader)
        for k, v in prev.items():
            if v is None and k in g:
                # was absent; remove if you want a clean state
                # but safer to just set back to None:
                g[k] = None
            else:
                g[k] = v

    # ── Search space: your globals with sensible bounds & sign constraints ─
    def suggest_params(trial):
        p = {}
        # Core polarity/magnitude
        p["COMPOUND_ALPHA"]            = trial.suggest_float("COMPOUND_ALPHA", 0.6, 0.8, step=0.01)
        p["NEUTRAL_WEIGHT"]            = trial.suggest_float("NEUTRAL_WEIGHT", 0.11, 0.25, step=0.01)
        p["NEGATIVE_WEIGHT"]           = trial.suggest_float("NEGATIVE_WEIGHT", 1.35, 1.55, step=0.01)
        p["BIAS"]                      = trial.suggest_float("BIAS", 0.01, 0.10, step=0.01)

        # Tokens
        p["POS_TOKEN_SCALAR"]          = trial.suggest_float("POS_TOKEN_SCALAR", 1.0, 2.0, step=0.1)
        p["NEG_TOKEN_SCALAR"]          = trial.suggest_float("NEG_TOKEN_SCALAR", 1.0, 2.0, step=0.1)
        p["POS_TOKEN_ADJ"]             = trial.suggest_float("POS_TOKEN_ADJ", 0.0, 2.0, step=0.1)
        p["NEG_TOKEN_ADJ"]             = trial.suggest_float("NEG_TOKEN_ADJ", 0.0, 2.0, step=0.1)

        # Attenuators/modifiers
        p["B_DECR_MAG"]                 = trial.suggest_float("B_DECR_MAG", 0.1, 1.2, step=0.1)
        p["B_DECR"]                     = -p["B_DECR_MAG"]
        p["N_SCALAR_MAG"]               = trial.suggest_float("N_SCALAR_MAG", 0.1, 2.4, step=0.1)
        p["N_SCALAR"]                   = -p["N_SCALAR_MAG"]
        p["B_INCR"]                     = trial.suggest_float("B_INCR", p["B_DECR"], p["B_DECR"])
        #p["C_INCR"]                    = -trial.suggest_float("C_INCR", 0.1, 1.2, step=0.1)

        # Structure/context
        p["FIRST_PARAGRAPH_MULT"]      = trial.suggest_float("FIRST_PARAGRAPH_MULT", 1.20, 1.50, step=0.01)
        p["LAST_PARAGRAPH_MULT"]       = trial.suggest_float("LAST_PARAGRAPH_MULT", 1.50, 1.70, step=0.01)
        p["FIRST_SENT_PARAGRAPH_MULT"] = trial.suggest_float("FIRST_SENT_PARAGRAPH_MULT", 0.95, 1.15, step=0.01)
        p["LAST_SENT_PARAGRAPH_MULT"]  = trial.suggest_float("LAST_SENT_PARAGRAPH_MULT", 1.30, 1.50, step=0.01)
        p["QUOTE_TITLE_BOOST"]               = trial.suggest_float("QUOTE_TITLE_BOOST", 1.11, 1.31, step=0.01)
        p["QUOTE_PASSAGE_BOOST"]               = trial.suggest_float("QUOTE_PASSAGE_BOOST", 0.5, 0.7, step=0.01)
        p["QUOTE_WORD_BOOST"]               = trial.suggest_float("QUOTE_WORD_BOOST", 0.85, 1.05, step=0.01)
        p["QUOTE_SHORT_BOOST"]               = trial.suggest_float("QUOTE_SHORT_BOOST", 0.90, 1.10, step=0.01)
        p["SUBJECT_BOOST"]             = trial.suggest_float("SUBJECT_BOOST", 1.30, 1.60, step=0.01)
        p["ARTIST_BOOST"]             = trial.suggest_float("ARTIST_BOOST", 1.55, 1.75, step=0.01)

        # Thresholds
        #p["QUOTE_TITLE_LEN_MIN"]       = trial.suggest_int("QUOTE_TITLE_LEN_MIN", 1, 2)
        #p["QUOTE_TITLE_LEN_MAX"]       = trial.suggest_int("QUOTE_TITLE_LEN_MAX", 3, 7)
        #p["QUOTE_TITLECASE_RATIO_THRESHOLD"] = trial.suggest_float("QUOTE_TITLECASE_RATIO_THRESHOLD", 0.2, 0.9)
        return p

    # ── Load gold data ─────────────────────────────────────────────────────
    GOLD_DIR = Path(paths.GOLD_TEXTS_DIR)
    assert GOLD_DIR.is_dir(), "Missing folder gold_sampled_regression_texts/"

    corpus = load_corpus(CORPUS_PATH)
    slug2meta = {r["id"].split("::")[0]: r for r in corpus}

    gold_texts, gold_scores, gold_name_tokens = [], [], []
    for fn in sorted(GOLD_DIR.glob("*.txt")):
        content = fn.read_text(encoding="utf-8").strip()
        try:
            hdr, body = content.split("\n\n", 1)
            score_0_10 = float(hdr.split(":", 1)[1].strip())
        except Exception as e:
            warnings.warn(f"[⚠] Could not parse {fn.name}: {e}")
            continue
        gold_texts.append(strip_gold_separator(body))  # FIX F18
        gold_scores.append((score_0_10 / 5.0) - 1.0)  # map 0–10 → [-1,1]

        meta   = slug2meta.get(fn.stem, {})
        artist = meta.get("artist_name", "")
        title  = meta.get("title", "")
        if fix_enabled("F17") and not meta:
            # FIX F17: corpus ids start with "<date>_<slug>.txt", but the gold file names are
            # "<date>_<slug>.txt__Artist - Title__Author.txt", so fn.stem never matched and the original tuned with
            # NO artist/title names at all, while corpus scoring uses them. Look the review up by its real id;
            # if that fails, take the names from the file name as quick_eval_main() does.
            meta   = slug2meta.get(fn.name.split(".txt", 1)[0] + ".txt", {})
            artist = meta.get("artist_name", "")
            title  = meta.get("title", "")
            if not artist and "__" in fn.name:
                parts = fn.name.split("__")
                if len(parts) >= 2 and " - " in parts[1]:
                    artist, title = parts[1].split(" - ", 1)
        toks = {
            tok.lower()
            for name in (artist, title) if name
            for tok in re.findall(r"\w+", name)
            if len(tok) >= 3
        }
        gold_name_tokens.append(toks)

    y = np.asarray(gold_scores, dtype=np.float64)
    n = len(y)
    assert n > 0, "No gold items loaded."

    # ── Resources & spaCy cache (single-threaded) ──────────────────────────
    lex, mods    = load_lexicon(LEXICON_PATH)
    subj_weights = load_subject_nouns(SUBJECTS_PATH)

    # One shared NLP to keep it fast and single-threaded
    shared = CustomVADER(lex, mods, subj_weights)  # builds nlp
    nlp = shared.nlp
    docs = list(nlp.pipe(gold_texts, batch_size=32, n_process=1))

    # ── Quantile bins for stratification ───────────────────────────────────
    def quantile_bins(y_vals, q=n_quantile_bins, min_size=min_bin_size):
        y_vals = np.asarray(y_vals, dtype=float)
        qs = np.linspace(0, 1, q + 1)
        edges = np.unique(np.quantile(y_vals, qs))
        bin_ids = np.digitize(y_vals, edges[1:-1], right=False)
        counts = np.bincount(bin_ids, minlength=max(1, len(edges) - 1))
        for b in range(len(counts)):
            if counts[b] > 0 and counts[b] < min_size:
                left = b - 1 if b > 0 else None
                right = b + 1 if b + 1 < len(counts) else None
                if left is not None and counts[left] > 0:
                    bin_ids[bin_ids == b] = left
                elif right is not None and counts[right] > 0:
                    bin_ids[bin_ids == b] = right
                counts = np.bincount(bin_ids, minlength=len(counts))
        return bin_ids

    y_quant_bins = quantile_bins(y, q=n_quantile_bins, min_size=min_bin_size)
    if len(np.unique(y_quant_bins)) < 2:
        y_quant_bins = np.digitize(y, y_bins_fallback, right=False)

    # ── CV splits: StratifiedKFold on quantile bins ────────────────────────
    skf_outer = StratifiedKFold(n_splits=n_splits_outer, shuffle=shuffle, random_state=random_state)
    outer_splits = list(skf_outer.split(np.zeros(len(y)), y_quant_bins))

    def gen_inner_splits(train_idx):
        bins_train = y_quant_bins[train_idx]
        skf_inner = StratifiedKFold(n_splits=n_splits_inner, shuffle=shuffle, random_state=random_state)
        return list(skf_inner.split(np.zeros(len(train_idx)), bins_train))

    # ── Metrics (with SignRecall) ──────────────────────────────────────────
    def _neg_recall(y_true, y_pred, eps=0.1):
        m = (y_true < -eps)
        return float(np.mean(y_pred[m] < 0.0)) if m.any() else np.nan

    def _pos_recall(y_true, y_pred, eps=0.1):
        m = (y_true > eps)
        return float(np.mean(y_pred[m] > 0.0)) if m.any() else np.nan

    def _sign_recall(y_true, y_pred, eps=0.1, b=0.5, p=1): #b=1 p=0 bal, b=0.0 p=1 acc
        nr = _neg_recall(y_true, y_pred, eps=eps)
        pr = _pos_recall(y_true, y_pred, eps=eps)
        if np.isfinite(nr) and np.isfinite(pr):
            return float((1 - b) * ((pr + nr) / 2) + b * (1 - abs(pr - nr)**p))
        return np.nan

    def metrics(y_true, y_pred):
        rho, _ = spearmanr(y_true, y_pred)
        try:
            tau, _ = kendalltau(y_true, y_pred, variant="b")
        except TypeError:
            tau, _ = kendalltau(y_true, y_pred)
        pear, _ = pearsonr(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae  = float(mean_absolute_error(y_true, y_pred))
        r2   = float(r2_score(y_true, y_pred))
        # tie-rate
        eps = 1e-4
        nloc = len(y_pred)
        if nloc >= 2:
            diffs = np.abs(y_pred[:, None] - y_pred[None, :])
            tie_pairs   = int(np.count_nonzero(np.triu(diffs < eps, 1)))
            total_pairs = nloc * (nloc - 1) // 2
            tie_rate = tie_pairs / total_pairs
        else:
            tie_rate = 0.0
        saturation = float(np.mean(np.abs(y_pred) >= 0.95))
        neg_r = _neg_recall(y_true, y_pred)
        pos_r = _pos_recall(y_true, y_pred)
        sign_r = _sign_recall(y_true, y_pred, eps=(mae/2), b=0.5, p=0.5) #2/3, 1/3
        return {
            "spearman": float(0.0 if not np.isfinite(rho) else rho),
            "kendall":  float(0.0 if not np.isfinite(tau) else tau),
            "pearson":  float(0.0 if not np.isfinite(pear) else pear),
            "rmse": rmse, "mae": mae, "r2": r2,
            "tie_rate": tie_rate, "saturation": saturation,
            "neg_recall": neg_r, "pos_recall": pos_r, "sign_recall": sign_r,
        }

    def variance_penalty(y_true, y_pred):
        std_y = float(np.std(y_true))
        std_target = target_pred_std_frac * std_y
        std_pred = float(np.std(y_pred))
        return max(0.0, (std_target - std_pred))

    # ── Evaluate a param set over outer folds (RAW, with global writes) ────
    def eval_params_over_outer(params):
        # Build full param set = base + trial overrides, but only PARAM_KEYS
        full_params = {k: base_globals.get(k, vars(_custom_vader).get(k)) for k in PARAM_KEYS}
        full_params.update({k: v for k, v in params.items() if k in PARAM_KEYS})

        prev = _apply_globals(full_params)
        try:
            analyser = CustomVADER(lex, mods, subj_weights, nlp=nlp)
            raw = np.empty(n, dtype=np.float64)
            for i, (doc, toks) in enumerate(zip(docs, gold_name_tokens)):
                raw[i] = analyser.score_review(doc, toks)["compound"]

            fold_ms = []
            for (train_idx, test_idx) in outer_splits:
                y_test  = y[test_idx]
                y_pred  = raw[test_idx]
                m = metrics(y_test, y_pred)
                m["var_pen"] = variance_penalty(y_test, y_pred)
                # guard on extreme booster asymmetry
                b_ratio = abs(full_params["B_INCR"]) / (abs(full_params["B_DECR"]) + 1e-6) #################################
                m["booster_asym"] = b_ratio
                fold_ms.append(m)

            return {k: float(np.nanmean([fm[k] for fm in fold_ms])) for k in fold_ms[0].keys()}
        finally:
            _restore_globals(prev)

    def nested_eval(params):
        return eval_params_over_outer(params)

    # ── Optuna objective(s) ────────────────────────────────────────────────
    def objective_single(trial):
        params = suggest_params(trial)
        agg = nested_eval(params) if nested else eval_params_over_outer(params)

        for k, v in agg.items():
            trial.set_user_attr(k, float(v))

        if multi_objective:
            tau = agg["kendall"]
            sign_r = 0.0 if (agg["sign_recall"] is None or np.isnan(agg["sign_recall"])) else agg["sign_recall"]
            rmse = agg["rmse"]
            return tau, sign_r, rmse

        # scalarized alternative
        score = (w_tau * agg["kendall"]) - (w_rmse * agg["rmse"]) + (w_signrecall * (0.0 if np.isnan(agg["sign_recall"]) else agg["sign_recall"]))
        if agg["tie_rate"] > 0.20:
            score -= tie_rate_penalty * (agg["tie_rate"] - 0.20) / 0.80
        score -= var_reg_alpha * agg["var_pen"]
        if agg.get("booster_asym", 1.0) > 6.0:
            score -= 0.01 * (agg["booster_asym"] - 6.0)
        return float(score)

    # ── Run Optuna ─────────────────────────────────────────────────────────
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if multi_objective:
        sampler = optuna.samplers.NSGAIISampler(
            seed=random_state if fix_enabled("F14") else None,  # FIX F14: the multi-objective sampler ignored the seed argument
            population_size=20,
            crossover_prob=0.92,
            mutation_prob=1/23,
            swapping_prob=0.0,
            constraints_func=lambda t: [
                max(0.0, t.user_attrs.get("tie_rate",     0.0) - 0.05),   # discourage too many ties
                max(0.0, t.user_attrs.get("saturation",   0.0) - 0.05),   # cap extreme doc-level preds
                max(0.0, t.user_attrs.get("rmse",         0.0) - 0.75),   # RMSE must be ≤0.75
                max(0.0, t.user_attrs.get("mae",          0.0) - 0.60),   # MAE must be ≤0.60
                max(0.0, 0.10 - t.user_attrs.get("kendall",      0.0)),   # Kendall τ must be ≥0.10
                max(0.0, 0.15 - t.user_attrs.get("spearman",     0.0)),   # Spearman ρ must be ≥0.15
                max(0.0, 0.15 - t.user_attrs.get("pearson",      0.0)),   # Pearson r must be ≥0.15
                max(0.0, 0.60 - t.user_attrs.get("neg_recall",   0.0)),   # neg_recall must be ≥0.60
                max(0.0, 0.60 - t.user_attrs.get("pos_recall",   0.0)),   # pos_recall must be ≥0.60
                max(0.0, abs(t.user_attrs.get("pos_recall",   0.0) - t.user_attrs.get("neg_recall",   0.0)) - 0.20),
            ]
        )
        study = optuna.create_study(
            directions=["maximize", "maximize", "minimize"],
            sampler=sampler
            #study_name="custom_vader_search_2",
            #load_if_exists=True
        )
    else:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=random_state),
        )

    s = {k: base_globals.get(k, vars(_custom_vader).get(k)) for k in PARAM_KEYS}
    study.enqueue_trial(s)

    study.optimize(objective_single, n_trials=n_trials, n_jobs=1,
            gc_after_trial=True, show_progress_bar=True)
    
    # ── Select best trials & build ensemble (RAW) ──────────────────────────
    def proxy_score(attrs):
        tau = attrs.get("kendall", 0.0)
        rmse = attrs.get("rmse", 9.9)
        sr   = attrs.get("sign_recall", 0.0)
        score = (w_tau * tau) - (w_rmse * rmse) + (w_signrecall * (0.0 if np.isnan(sr) else sr))
        if attrs.get("tie_rate", 0.0) > 0.20:
            score -= tie_rate_penalty * (attrs["tie_rate"] - 0.20) / 0.80
        score -= var_reg_alpha * attrs.get("var_pen", 0.0)
        return float(score)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert completed, "No completed trials."
    top_trials = sorted(completed, key=lambda t: proxy_score(t.user_attrs), reverse=True)[:max(1, ensemble_top_k)]
    best_params = top_trials[0].params

    print("\n🏆 Selection (top 3 shown):")
    for t in top_trials[:3]:
        ua = t.user_attrs
        print(f"  τ={ua.get('kendall',0):.3f}  RMSE={ua.get('rmse',9):.3f}  SignR={ua.get('sign_recall',0):.3f}  tie={ua.get('tie_rate',0):.3f}")

    # Build ensemble predictions: for each top trial, apply globals → score
    raw_preds_matrix = np.zeros((len(top_trials), n), dtype=np.float64)
    for a_idx, t in enumerate(top_trials):
        trial_params = t.params
        # convert to full param set (base + overrides)
        full_params = {k: base_globals.get(k, vars(_custom_vader).get(k)) for k in PARAM_KEYS}
        # map MAG helpers to signed before apply
        if "B_DECR_MAG" in trial_params:
            trial_params = dict(trial_params)
            trial_params["B_DECR"] = -abs(trial_params["B_DECR_MAG"])
            trial_params.pop("B_DECR_MAG", None)
        if "N_SCALAR_MAG" in trial_params:
            trial_params["N_SCALAR"] = -abs(trial_params["N_SCALAR_MAG"])
            trial_params.pop("N_SCALAR_MAG", None)
        full_params.update({k: v for k, v in trial_params.items() if k in PARAM_KEYS})

        prev = _apply_globals(full_params)
        try:
            analyser = CustomVADER(lex, mods, subj_weights, nlp=nlp)
            for i, (doc, toks) in enumerate(zip(docs, gold_name_tokens)):
                raw_preds_matrix[a_idx, i] = analyser.score_review(doc, toks)["compound"]
        finally:
            _restore_globals(prev)

    raw_ensemble = np.mean(raw_preds_matrix, axis=0)

    # Evaluate ensemble over outer folds
    def eval_vector_over_outer(vec):
        fold_ms = []
        for (train_idx, test_idx) in outer_splits:
            y_test = y[test_idx]
            y_pred = vec[test_idx]
            m = metrics(y_test, y_pred)
            m["var_pen"] = variance_penalty(y_test, y_pred)
            fold_ms.append(m)
        return {k: float(np.nanmean([fm[k] for fm in fold_ms])) for k in fold_ms[0].keys()}

    print("\n📊 Ensemble (RAW, no calibration) across top-K params:")
    raw_metrics = eval_vector_over_outer(raw_ensemble)
    for k in ["spearman","kendall","pearson","rmse","mae","r2","neg_recall","pos_recall","sign_recall","tie_rate","saturation"]:
        print(f"  {k:>12s}: {raw_metrics[k]:.4f}")

    # ── Persist chosen Top-1 params (merge & write) ────────────────────────
    # normalize MAG helpers into signed values before saving
    bp = dict(best_params)
    if "B_DECR_MAG" in bp:
        bp["B_DECR"] = -abs(bp.pop("B_DECR_MAG"))
    if "N_SCALAR_MAG" in bp:
        bp["N_SCALAR"] = -abs(bp.pop("N_SCALAR_MAG"))
    # keep only recognized PARAM_KEYS
    bp = {k: v for k, v in bp.items() if k in PARAM_KEYS}

    merged = dict(base_globals)
    merged.update(bp)
    Path(GLOBALS_PATH).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\n💾 Saved {list(bp.keys())} to {GLOBALS_PATH}")

    # ── Final summary ──────────────────────────────────────────────────────
    print("\n=== FINAL SUMMARY (RAW ONLY) ===")

    # Helper: map trial.params to signed keys you actually care about
    def _normalize_params(p):
        q = dict(p)
        if "B_DECR_MAG" in q:
            q["B_DECR"] = -abs(q.pop("B_DECR_MAG"))
        if "N_SCALAR_MAG" in q:
            q["N_SCALAR"] = -abs(q.pop("N_SCALAR_MAG"))
        return q

    def _is_close(a, b, rtol=0.08, atol=1e-3):
        return abs(a - b) <= (atol + rtol * max(abs(a), abs(b)))

    # Show, for each PARAM_KEYS entry, up to 3 values that are *not* close to each other,
    # gathered from your already-computed `top_trials` (best-first order).
    print("Per-parameter: top-3 distinct values from best trials (not-close dedup):")
    for key in PARAM_KEYS:
        picked = []
        for t in top_trials:
            v = _normalize_params(t.params).get(key, None)
            if v is None:
                continue
            if not any(_is_close(v, u) for u in picked):
                picked.append(v)
            if len(picked) >= 3:
                break
        if picked:
            vals = " | ".join(f"{x:.6g}" for x in picked)
        else:
            vals = "(not tuned / absent)"
        print(f"  - {key}: {vals}")

    print("\nRaw ensemble (outer-CV mean):")
    for k in ["spearman","kendall","pearson","rmse","mae","r2","neg_recall","pos_recall","sign_recall","tie_rate","saturation"]:
        print(f"  {k:>12s}: {raw_metrics[k]:.4f}")

    return {
        "best_params": bp,
        "raw_metrics": raw_metrics,
        "study": study,
    }


if __name__ == "__main__":
    #quick_eval_main()

# ----------------------------------------------------------------------
    results = tune(
        # ── Cross-validation settings ──
        n_splits_outer=5,        # number of outer CV folds (3 for quicker test; use 5 for final runs)
        n_splits_inner=2,        # number of inner folds if nested=True (not used here since nested=False)
        nested=False,            # whether to do nested CV (False = just outer CV)
        shuffle=True,            # shuffle folds before splitting to avoid ordered bias
        random_state=1,          # seed for reproducibility (controls shuffling & Optuna sampler)

        # ── Optuna tuning settings ──
        n_trials=200,            # number of Optuna trials to run (small = smoke test; bigger = better search)
        multi_objective=True,    # True = optimize τ-b ↑, SignRecall ↑, RMSE ↓ jointly (via NSGA-II)
                                 # False = scalarized single-objective optimization

        # ── Scalarized objective weights (only used if multi_objective=False) ──
        w_tau=1.0,               # weight for Kendall’s τ-b correlation (higher = stronger ranking)
        w_rmse=0.25,             # weight for RMSE penalty (lower error = better)
        w_signrecall=0.75,        #1.1 weight for sign recall (balance between pos/neg detection)
        tie_rate_penalty=0.0,    # penalty if too many near-identical predictions (tie-rate > 20%)

        # ── Regularization controls ──
        target_pred_std_frac=0.50, # encourage model’s output std to be ≥ 50% of gold std (avoid collapse)
        var_reg_alpha=0.00,        # how strongly to penalize under-dispersed predictions

        # ── Ensemble settings ──
        ensemble_top_k=5,        # average predictions of top-K trials (robustness against noisy optima)

        # ── Quantile binning for stratified folds ──
        n_quantile_bins=6,       # number of quantile bins for stratified CV (handles skew)
        min_bin_size=3,          # minimum bin size; merges smaller bins to avoid empty folds

        # ── Fallback bins (if quantile bins degenerate) ──
        y_bins_fallback=(-1.0, -0.25, 0.0, 0.25, 0.50, 1.01),  
                                 # fixed bin edges in [-1,1] sentiment space
                                 # last edge 1.01 ensures gold=+1.0 doesn’t spill out of last bin
    )
    quick_eval_main()
