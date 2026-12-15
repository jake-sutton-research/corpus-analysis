"""For each tunable name, change it the way tune() does (rebinding the module-level name), rebuild the analyser,
and record scores on 25 gold reviews. Captures which parameters affect scores in the ORIGINAL code."""
import json, sys, re
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import review_analyser as ra
import importlib, os
target = importlib.import_module(os.environ.get("ANALYSER_PARAM_MODULE", "review_analyser"))  # module whose names tune() rebinds
lexicon, mods = ra.load_lexicon(ra.LEXICON_PATH); subj = ra.load_subject_nouns(ra.SUBJECTS_PATH)
import spacy
nlp = spacy.load(ra.SPACY_MODEL, disable=ra.SPACY_DISABLES)
files = sorted(Path(__import__("os").environ.get("GOLD_DIR", "gold_sampled_regression_texts")).glob("*.txt"))[::12]
texts = [f.read_text(encoding="utf-8").strip().split("\n\n", 1)[1].strip() for f in files]
names = [{t for t in re.findall(r"\w+", f.name.split("__")[1]) if len(t) >= 3} if "__" in f.name else set() for f in files]
docs = list(nlp.pipe(texts))
def run():
    a = ra.CustomVADER(lexicon, mods, subj, nlp=nlp)
    return [a.score_review(d, n) for d, n in zip(docs, names)]
KEYS = ["COMPOUND_ALPHA","NEGATIVE_WEIGHT","NEUTRAL_WEIGHT","BIAS","NEG_TOKEN_SCALAR","POS_TOKEN_SCALAR","NEG_TOKEN_ADJ","POS_TOKEN_ADJ",
        "B_INCR","B_DECR","C_INCR","N_SCALAR","FIRST_PARAGRAPH_MULT","LAST_PARAGRAPH_MULT","FIRST_SENT_PARAGRAPH_MULT","LAST_SENT_PARAGRAPH_MULT",
        "QUOTE_WORD_BOOST","QUOTE_SHORT_BOOST","QUOTE_PASSAGE_BOOST","QUOTE_TITLE_BOOST","ARTIST_BOOST","SUBJECT_BOOST",
        "QUOTE_TITLE_LEN_MIN","QUOTE_TITLE_LEN_MAX","QUOTE_TITLECASE_RATIO_THRESHOLD","TITLECASE_RATIO_THRESHOLD"]
NEW = {"QUOTE_TITLE_LEN_MIN": 1, "QUOTE_TITLE_LEN_MAX": 8, "QUOTE_TITLECASE_RATIO_THRESHOLD": 0.95, "TITLECASE_RATIO_THRESHOLD": 0.95,
       "NEG_TOKEN_ADJ": -0.25, "POS_TOKEN_ADJ": 0.25, "C_INCR": -0.4, "BIAS": 0.2}
base = run(); out = {"files": [f.name for f in files], "base": base, "perturbed": {}}
for k in KEYS:
    had = hasattr(target, k); old = getattr(target, k, None)
    new = NEW.get(k, (old * 1.37 if old else 0.5))
    setattr(target, k, new)
    res = run()
    if had: setattr(target, k, old)
    else: delattr(target, k)
    changed = sum(1 for x, y in zip(base, res) if x != y)
    out["perturbed"][k] = {"old": old, "new": new, "existed_in_module": had, "n_docs_changed": changed, "scores": res}
    print(f"{k:34s} existed={had!s:5s} old={old} new={new} docs_changed={changed}/{len(docs)}")
assert run() == base, "state not restored"
json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True, default=float)
