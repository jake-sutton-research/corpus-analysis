"""Evaluate CustomVADER on the 300 human-scored reviews (rank, error, saturation and tie statistics).

Moved unchanged from review_analyser.py.
    python -m corpus_analysis.evaluation.quick_eval
"""

from corpus_analysis import paths

from corpus_analysis.sentiment.custom_vader import (
    CustomVADER,
)
from corpus_analysis.sentiment.loaders import (
    load_corpus,
    load_lexicon,
    load_subject_nouns,
    strip_gold_separator,
)
from corpus_analysis.sentiment.quotes import (
    find_outer_quotes,
)
from corpus_analysis.sentiment.settings import (
    CORPUS_PATH,
    LEXICON_PATH,
    N_PROCESS,
    SUBJECTS_PATH,
)
from corpus_analysis.config import fix_enabled
from corpus_analysis.visualisation.pred_vs_gold import (
    plot_pred_vs_gold,
)


def quick_eval_main():
    """
    Run CustomVADER on the 300 gold-labelled reviews in ./gold_sampled_regression_texts
    and print:
      • Rank stats: Spearman’s ρ, Kendall’s τ-b, Pearson r
      • Error stats (on 0–10 scale): RMSE, MAE, R²
      • Doc-level saturation: % of docs with |compound| ≥ 0.95
      • Tie-rate: share of unordered doc pairs with |Δ compound| < 1e-4
      • Sentence-level saturation: % of meaningful sentences with |compound| ≥ 0.95
        + per-doc median & IQR of sentence saturation
    """
    import json, math, re, warnings
    from pathlib import Path

    import numpy as np
    from scipy.stats import spearmanr, kendalltau, pearsonr
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    # ── 1) Load configs/resources exactly like normal operation ─────────────
    lexicon, modifier_types = load_lexicon(LEXICON_PATH)
    subject_weights         = load_subject_nouns(SUBJECTS_PATH)
    analyser = CustomVADER(lexicon, modifier_types, subject_weights)

    # ── 2) Collect gold data + name_tokens via corpus cache ────────────────
    gold_dir = Path(paths.GOLD_TEXTS_DIR)
    assert gold_dir.is_dir(), "Missing gold_sampled_regression_texts/"

    corpus         = load_corpus(CORPUS_PATH)
    corpus_by_slug = {rev["id"].split("::")[0]: rev for rev in corpus}

    gold_texts, gold_scores, gold_name_tokens = [], [], []

    for fn in sorted(gold_dir.glob("*.txt")):
        txt = fn.read_text(encoding="utf-8").strip()
        try:
            hdr, body = txt.split("\n\n", 1)
            score = float(hdr.split(":", 1)[1].strip())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[⚠] Could not parse {fn.name}: {e}")
            continue

        gold_texts.append(strip_gold_separator(body.strip()))  # FIX F18
        gold_scores.append((score / 5.0) - 1.0)

        slug  = fn.name.split(".txt", 1)[0]  # "YYYY-MM-DD_slug"
        meta  = corpus_by_slug.get(slug, {})
        if fix_enabled("F17") and not meta:
            # FIX F17: corpus ids end in ".txt", so the lookup above never matched and the names came from the file
            # name instead (19 of the 300 file names have no usable "Artist - Title" part). Use the corpus entry,
            # which is what corpus scoring uses.
            meta = corpus_by_slug.get(slug + ".txt", {})
        artist_name  = meta.get("artist_name", "")
        review_title = meta.get("title", "")

        # fallback to filename metadata if corpus miss
        if not artist_name and "__" in fn.name:
            parts = fn.name.split("__")
            if len(parts) >= 2 and " - " in parts[1]:
                artist_name, review_title = parts[1].split(" - ", 1)

        ntoks = {
            tok.lower()
            for name in (artist_name, review_title)
            if name
            for tok in re.findall(r"\w+", name)
            if len(tok) >= 3
        }
        gold_name_tokens.append(ntoks)

    y = np.array(gold_scores, dtype=np.float64)

    # ── 3) Run CustomVADER once over all reviews ───────────────────────────
    # Pipe to docs once so we can reuse for sentence-level diagnostics
    docs = list(analyser.nlp.pipe(gold_texts, batch_size=32, n_process=N_PROCESS))

    compounds   = []
    for ntoks, doc in zip(gold_name_tokens, docs):
        comp = analyser.score_review(doc, ntoks)["compound"]     # [-1, 1]
        compounds.append(comp)

    compounds  = np.asarray(compounds, dtype=np.float64)
    
    # ── 4) Rank & error statistics ─────────────────────────────────────────
    spearman_r, _ = spearmanr(y, compounds)
    # Prefer τ-b; fall back if SciPy version doesn’t support variant kwarg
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

    neg_recall = _neg_recall(y, compounds, eps=mae/2)

    def _pos_recall(y_true, y_pred, eps=0.1):
        m = (y_true > eps)
        return float(np.mean(y_pred[m] > 0.0)) if m.any() else np.nan

    pos_recall = _pos_recall(y, compounds, eps=mae/2)

    # ── 5) Doc-level saturation & tie-rate (on raw compounds) ──────────────
    saturation = float(np.mean(np.abs(compounds) >= 0.95))  # fraction of docs

    eps = 1e-4
    n = len(compounds)
    if n >= 2:
        diffs = np.abs(compounds[:, None] - compounds[None, :])
        tie_pairs   = int(np.count_nonzero(np.triu(diffs < eps, 1)))  # i<j only
        total_pairs = n * (n - 1) // 2
        tie_rate = tie_pairs / total_pairs
    else:
        tie_rate = 0.0

    # ── 6) Sentence-level saturation (meaningful sentences only) ───────────
    sent_sat_counts = []
    sent_meaningful_counts = []
    for ntoks, doc in zip(gold_name_tokens, docs):
        # reuse same quote detection as the scorer
        quote_spans = sorted(find_outer_quotes(doc.text), key=lambda t: (t[0], t[1]))
        sat = 0
        total = 0
        for sent in doc.sents:
            scores, tok_count, _ = analyser.score_sentence(sent, ntoks, quote_spans)
            if tok_count == 0:
                continue
            if scores["pos"] == 0.0 and scores["neg"] == 0.0:
                continue  # ignore purely neutral sentences
            total += 1
            if abs(scores["compound"]) >= 0.95:
                sat += 1
        sent_sat_counts.append(sat)
        sent_meaningful_counts.append(total)

    sent_sat_counts = np.asarray(sent_sat_counts, dtype=np.int32)
    sent_meaningful_counts = np.asarray(sent_meaningful_counts, dtype=np.int32)

    total_meaningful_sents = int(sent_meaningful_counts.sum())
    total_sat_sents = int(sent_sat_counts.sum())
    if total_meaningful_sents > 0:
        sentence_saturation = total_sat_sents / total_meaningful_sents
    else:
        sentence_saturation = 0.0

    # Per-doc distribution (ignore docs with 0 meaningful sentences)
    mask = sent_meaningful_counts > 0
    if mask.any():
        per_doc_rates = sent_sat_counts[mask] / sent_meaningful_counts[mask]
        q25, q50, q75 = np.quantile(per_doc_rates.astype(np.float64), [0.25, 0.50, 0.75])
    else:
        q25 = q50 = q75 = 0.0

    # ── 7) Report ──────────────────────────────────────────────────────────
    print("\n=== Quick evaluation on the 300 gold reviews ===")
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

    # ── 8) Biggest disagreements ───────────────────────────────────────────
    diffs = np.abs(compounds - y)
    top_idx = np.argsort(diffs)[::-1][:10]

    print("Top 10 reviews with largest |human − model| differences:")
    for i in top_idx:
        slug = sorted(gold_dir.glob("*.txt"))[i].name
        human = y[i]
        model = compounds[i]
        print(f" {slug:35s}  human={human:+.3f}  model={model:+.3f}  Δ={model-human:+.3f}")

    plot_pred_vs_gold(gold_scores, compounds, title="Custom Model vs Human Scores")


if __name__ == "__main__":
    quick_eval_main()
