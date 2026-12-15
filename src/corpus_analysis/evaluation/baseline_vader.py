"""Baseline: evaluate standard (unmodified) VADER on the 300 human-scored reviews.

Moved unchanged from review_analyser.py.
    python -m corpus_analysis.evaluation.baseline_vader
"""

import spacy
from corpus_analysis import paths

from corpus_analysis.sentiment.loaders import (
    load_corpus,
)
from corpus_analysis.sentiment.settings import (
    CORPUS_PATH,
    N_PROCESS,
    SPACY_MODEL,
)
from corpus_analysis.visualisation.pred_vs_gold import (
    plot_pred_vs_gold,
)

from corpus_analysis.config import fix_enabled

def baseline_vader_eval_main():
    """
    Evaluate the default (unmodified) VADER on the 300 gold-labelled reviews in
    ./gold_sampled_regression_texts and print the same diagnostic stats as
    quick_eval_main(), for side-by-side comparison.

    Metrics reported:
      • Rank stats: Spearman’s ρ, Kendall’s τ-b, Pearson r
      • Error stats (on [-1, 1] target scale): RMSE, MAE, R²
      • Doc-level saturation: % of docs with |compound| ≥ 0.95
      • Tie-rate: share of unordered doc pairs with |Δ compound| < 1e-4
      • Sentence-level saturation: % of meaningful sentences with |compound| ≥ 0.95
        + per-doc median & IQR of sentence saturation
    """
    import math
    import warnings
    from pathlib import Path

    import numpy as np
    from scipy.stats import spearmanr, kendalltau, pearsonr
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    # ── 1) Collect gold data exactly like quick_eval_main() ─────────────────
    if fix_enabled("F12"):
        # FIX F12: make the baseline independent of whether a CustomVADER was created earlier in the same process.
        from corpus_analysis.sentiment.custom_vader import restore_standard_vader
        restore_standard_vader()
    gold_dir = Path(paths.GOLD_TEXTS_DIR)
    assert gold_dir.is_dir(), "Missing gold_sampled_regression_texts/"

    corpus         = load_corpus(CORPUS_PATH)
    corpus_by_slug = {rev["id"].split("::")[0]: rev for rev in corpus}

    gold_texts  = []
    gold_scores = []

    for fn in sorted(gold_dir.glob("*.txt")):
        txt = fn.read_text(encoding="utf-8").strip()
        try:
            hdr, body = txt.split("\n\n", 1)
            score = float(hdr.split(":", 1)[1].strip())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[⚠] Could not parse {fn.name}: {e}")
            continue

        from corpus_analysis.sentiment.loaders import strip_gold_separator
        gold_texts.append(strip_gold_separator(body.strip()))  # FIX F18
        # Map human 0–10 to VADER-style [-1, 1]
        gold_scores.append((score / 5.0) - 1.0)

        # (We don't need name tokens for the baseline.)
        _ = corpus_by_slug.get(fn.name.split(".txt", 1)[0], {})

    y = np.asarray(gold_scores, dtype=np.float64)

    # ── 2) Run stock VADER over full documents ─────────────────────────────
    analyzer = SentimentIntensityAnalyzer()
    compounds = np.asarray(
        [analyzer.polarity_scores(text)["compound"] for text in gold_texts],
        dtype=np.float64
    )

    # ── 3) Rank & error statistics ─────────────────────────────────────────
    spearman_r, _ = spearmanr(y, compounds)
    try:
        kendall_t, _ = kendalltau(y, compounds, variant="b")
    except TypeError:
        kendall_t, _ = kendalltau(y, compounds)
    pearson_r, _ = pearsonr(y, compounds)

    rmse = math.sqrt(mean_squared_error(y, compounds))
    mae  = mean_absolute_error(y, compounds)
    r2   = r2_score(y, compounds)

    def _neg_recall(y_true, y_pred, eps=0.1):
        m = (y_true < -eps)
        return float(np.mean(y_pred[m] < 0.0)) if m.any() else np.nan

    neg_recall = _neg_recall(y, compounds)

    def _pos_recall(y_true, y_pred, eps=0.1):
        m = (y_true > eps)
        return float(np.mean(y_pred[m] > 0.0)) if m.any() else np.nan

    pos_recall = _pos_recall(y, compounds)

    # ── 4) Doc-level saturation & tie-rate ─────────────────────────────────
    saturation = float(np.mean(np.abs(compounds) >= 0.95))

    eps = 1e-4
    n = len(compounds)
    if n >= 2:
        diffs = np.abs(compounds[:, None] - compounds[None, :])
        tie_pairs   = int(np.count_nonzero(np.triu(diffs < eps, 1)))  # i<j only
        total_pairs = n * (n - 1) // 2
        tie_rate = tie_pairs / total_pairs
    else:
        tie_rate = 0.0

    # ── 5) Sentence-level saturation (baseline: plain sentence splits) ────
    nlp = spacy.load(SPACY_MODEL, disable=["ner", "textcat", "entity_ruler"])
    docs = list(nlp.pipe(gold_texts, batch_size=32, n_process=N_PROCESS))

    sent_sat_counts = []
    sent_meaningful_counts = []

    for doc in docs:
        sat = 0
        total = 0
        for sent in doc.sents:
            s = analyzer.polarity_scores(sent.text)
            # Count only non-neutral sentences the way quick_eval_main() does
            if s["pos"] == 0.0 and s["neg"] == 0.0:
                continue
            total += 1
            if abs(s["compound"]) >= 0.95:
                sat += 1
        sent_sat_counts.append(sat)
        sent_meaningful_counts.append(total)

    sent_sat_counts = np.asarray(sent_sat_counts, dtype=np.int32)
    sent_meaningful_counts = np.asarray(sent_meaningful_counts, dtype=np.int32)

    total_meaningful_sents = int(sent_meaningful_counts.sum())
    total_sat_sents = int(sent_sat_counts.sum())
    sentence_saturation = (
        total_sat_sents / total_meaningful_sents if total_meaningful_sents > 0 else 0.0
    )

    mask = sent_meaningful_counts > 0
    if mask.any():
        per_doc_rates = sent_sat_counts[mask] / sent_meaningful_counts[mask]
        q25, q50, q75 = np.quantile(per_doc_rates.astype(np.float64), [0.25, 0.50, 0.75])
    else:
        q25 = q50 = q75 = 0.0

    # ── 6) Report ──────────────────────────────────────────────────────────
    print("\n=== Baseline VADER evaluation on the 300 gold reviews ===")
    print(f"Spearman’s ρ : {spearman_r:7.4f}")
    print(f"Kendall  τ   : {kendall_t:7.4f}")
    print(f"Pearson   r  : {pearson_r:7.4f}")
    print(f"RMSE         : {rmse:7.4f}")
    print(f"MAE          : {mae:7.4f}")
    print(f"R²           : {r2:7.4f}")
    print(f"neg_recall   : {neg_recall:7.4f}")
    print(f"pos_recall   : {pos_recall:7.4f}")
    print(f"Saturation   : {100.0*saturation:6.2f}%  (|doc compound| ≥ 0.95)")
    print(f"Tie-rate     : {100.0*tie_rate:6.2f}%  (|Δ doc compound| < {eps})")
    print(f"Sentence-sat : {100.0*sentence_saturation:6.2f}%  (|sent compound| ≥ 0.95)")
    print(f" per-doc sat : median={100.0*q50:5.2f}%  IQR=[{100.0*q25:5.2f}%, {100.0*q75:5.2f}%]\n")

    plot_pred_vs_gold(gold_scores, compounds, title="VADER vs Human Scores")


if __name__ == "__main__":
    baseline_vader_eval_main()
