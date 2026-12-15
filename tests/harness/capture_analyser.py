"""Capture outputs of the ORIGINAL review_analyser.py. Run with cwd = original repository copy."""
import json, sys, re, hashlib, warnings, csv
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'src'); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
from fixtures_sentences import SENTENCES, REVIEWS, NAME_TOKENS
import numpy as np
import review_analyser as ra

def f(x):
    if isinstance(x, dict): return {k: f(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [f(v) for v in x]
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, np.ndarray): return f(x.tolist())
    return x
def dump(name, obj):
    (OUT / name).write_text(json.dumps(f(obj), indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")

PARAMS = ["B_INCR","B_DECR","C_INCR","N_SCALAR","FIRST_PARAGRAPH_MULT","LAST_PARAGRAPH_MULT","FIRST_SENT_PARAGRAPH_MULT",
 "LAST_SENT_PARAGRAPH_MULT","ARTIST_BOOST","SUBJECT_BOOST","QUOTE_WORD_BOOST","QUOTE_SHORT_BOOST","QUOTE_PASSAGE_BOOST",
 "QUOTE_TITLE_BOOST","QUOTE_TITLE_LEN_MIN","QUOTE_TITLE_LEN_MAX","TITLECASE_RATIO_THRESHOLD","NEG_TOKEN_SCALAR",
 "POS_TOKEN_SCALAR","NEG_TOKEN_ADJ","POS_TOKEN_ADJ","COMPOUND_ALPHA","NEGATIVE_WEIGHT","NEUTRAL_WEIGHT","BIAS"]
dump("params_effective.json", {k: getattr(ra, k) for k in PARAMS})
dump("params_defaults.json", {k: getattr(ra, "_DEFAULT_" + k) for k in PARAMS})
dump("other_constants.json", {k: getattr(ra, k) for k in ["GLOBALS_PATH","LEXICON_PATH","SUBJECTS_PATH","CORPUS_PATH","OUTPUT_CSV_PATH","SPACY_MODEL","SPACY_DISABLES","BATCH_SIZE","N_PROCESS"]})

lexicon, mods = ra.load_lexicon(ra.LEXICON_PATH)
subj = ra.load_subject_nouns(ra.SUBJECTS_PATH)
dump("loaded_lexicon.json", lexicon); dump("loaded_modifier_types.json", mods); dump("loaded_subject_weights.json", subj)
analyser = ra.CustomVADER(lexicon, mods, subj)
dump("analyser_state.json", {"lexicon": analyser.lexicon, "KEEP_RAW": sorted(analyser.KEEP_RAW), "booster_dict": dict(ra.vs.BOOSTER_DICT),
     "negate": list(ra.vs.NEGATE), "max_sent_mult": analyser.max_sent_mult, "max_sent_pos_mult": analyser.max_sent_pos_mult,
     "max_para_pos_mult": analyser.max_para_pos_mult, "vs_B_INCR": ra.vs.B_INCR, "vs_B_DECR": ra.vs.B_DECR, "vs_C_INCR": ra.vs.C_INCR, "vs_N_SCALAR": ra.vs.N_SCALAR})

def sent_records(doc, ntoks):
    q = ra.find_outer_quotes(doc.text)
    recs = []
    for s in doc.sents:
        sc, cnt, multi = analyser.score_sentence(s, ntoks, q)
        recs.append({"text": s.text, "scores": sc, "count": cnt, "multi": multi})
    return q, recs

# hand-written fixtures
fx = {"sentences": [], "reviews": []}
for variant, nt in (("no_names", ""), ("with_names", NAME_TOKENS)):
    for s in SENTENCES:
        doc = analyser.nlp(s)
        q, recs = sent_records(doc, nt)
        fx["sentences"].append({"variant": variant, "input": s, "quotes": q, "sentences": recs, "review": analyser.score_review(doc, nt),
                                "polarity_plain": analyser.polarity_scores(s)})
    for r in REVIEWS:
        doc = analyser.nlp(r)
        q, recs = sent_records(doc, nt)
        fx["reviews"].append({"variant": variant, "input": r, "quotes": q, "sentences": recs, "review": analyser.score_review(doc, nt)})
dump("fixtures_custom.json", fx)

# gold sample, exactly as quick_eval_main builds its inputs
corpus = ra.load_corpus(ra.CORPUS_PATH)
by_slug = {rev["id"].split("::")[0]: rev for rev in corpus}
names, texts, golds, nt_eval, nt_main = [], [], [], [], []
for fn in sorted(Path(__import__("os").environ.get("GOLD_DIR", "gold_sampled_regression_texts")).glob("*.txt")):
    txt = fn.read_text(encoding="utf-8").strip()
    hdr, body = txt.split("\n\n", 1)
    score = float(hdr.split(":", 1)[1].strip())
    slug = fn.name.split(".txt", 1)[0]
    meta = by_slug.get(slug, {})
    artist, title = meta.get("artist_name", ""), meta.get("title", "")
    if not artist and "__" in fn.name:
        parts = fn.name.split("__")
        if len(parts) >= 2 and " - " in parts[1]:
            artist, title = parts[1].split(" - ", 1)
    names.append(fn.name); texts.append(body.strip()); golds.append((score / 5.0) - 1.0)
    nt_eval.append({t.lower() for n in (artist, title) if n for t in re.findall(r"\w+", n) if len(t) >= 3})
    nt_main.append({t for n in (artist, title) if n for t in re.findall(r"\w+", n) if len(t) >= 3})
docs = list(analyser.nlp.pipe(texts, batch_size=32, n_process=ra.N_PROCESS))
gold = {}
for name, doc, g, a, b in zip(names, docs, golds, nt_eval, nt_main):
    q, recs = sent_records(doc, a)
    gold[name] = {"gold_scaled": g, "quotes": q, "sentences_evalstyle": recs,
                  "review_evalstyle_names": analyser.score_review(doc, a),
                  "review_mainstyle_names": analyser.score_review(doc, b),
                  "tokens": [[t.text, t.lemma_, t.pos_, t.dep_] for t in doc if not t.is_space]}
dump("gold_300_custom.json", gold)
diff_names = sum(1 for v in gold.values() if v["review_evalstyle_names"]["compound"] != v["review_mainstyle_names"]["compound"])
print("gold docs:", len(gold), "| docs whose score differs between eval-style and main-style name tokens:", diff_names)

# standard VADER created AFTER the custom analyser patched the package (finding B15)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
dump("vader_standard_after_custom.json", {"sentences": [sia.polarity_scores(s) for s in SENTENCES], "reviews": [sia.polarity_scores(r) for r in REVIEWS],
      "gold": {n: sia.polarity_scores(t) for n, t in zip(names, texts)}})

# corpus sample scored exactly as main() does, compared with committed ra_sentiment.csv
committed = {r["review_id"]: r for r in csv.DictReader(open(ra.OUTPUT_CSV_PATH, encoding="utf-8"))}
sample = [rev for i, rev in enumerate(corpus) if i % 40 == 0 and "2025" not in rev["date"]]
sdocs = analyser.nlp.pipe([r["text"] for r in sample], batch_size=ra.BATCH_SIZE, n_process=ra.N_PROCESS)
rows = {}
for rev, doc in zip(sample, sdocs):
    nt = {tok for name in (rev["artist_name"], rev["title"]) if name for tok in re.findall(r"\w+", name) if len(tok) >= 3}
    out = analyser.score_review(doc, nt)
    c = committed.get(rev["id"])
    rows[rev["id"]] = {"recomputed": out, "committed": {k: float(c[k]) for k in ("compound","pos","neg","neu","eval_sents")} if c else None}
dump("corpus_sample_vs_committed.json", rows)
d = np.array([abs(v["recomputed"]["compound"] - v["committed"]["compound"]) for v in rows.values() if v["committed"]])
print(f"corpus sample n={len(rows)} matched={len(d)} | identical={int((d==0).sum())} | <=1e-9: {int((d<=1e-9).sum())} | <=1e-3: {int((d<=1e-3).sum())} | max abs diff={d.max():.6g} | mean abs diff={d.mean():.6g}")
