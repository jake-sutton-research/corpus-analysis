"""Loading of the custom lexicon, the subject-noun weights and the corpus.

Moved unchanged from review_analyser.py.
"""

import json
import re



def load_lexicon(path):
    try:
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
        lexicon = {}
        modifier_types = {}
        for e in entries:
            ns  = e.get("new_score")
            eff = e.get("modifier_effect")
            lemma = e["token"].lower()
            pos   = e["pos"].lower()
            key   = f"{lemma}_{pos}"
            if eff in ("intensifier", "attenuator", "negator"):
                modifier_types[key] = eff
                continue
            if ns is None or ns == 0.0:
                continue
            lexicon[key] = max(-4.0, min(4.0, float(ns)))
        return lexicon, modifier_types
    except (FileNotFoundError, json.JSONDecodeError) as err:
        print(f"[⚠] Could not load lexicon file '{path}': {err}")
        return None, None


def load_subject_nouns(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        w = {}
        for grp in data.values():
            for noun, weight in grp.items():
                w[noun.lower()] = abs(float(weight))
        return w
    except (FileNotFoundError, json.JSONDecodeError) as err:
        print(f"[⚠] Could not load subject-noun file '{path}': {err}")
        return {}


def load_corpus(path):
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        pat = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+?)::(.+?)::(.+)")
        reviews = []
        for key, entry in raw.items():
            m = pat.match(key)
            date, title = ("", "")
            if m:
                date, slug, _, _ = m.groups()
                title = slug.replace("_", " ")
            reviews.append({
                "id":             key,
                "date":           date,
                "title":          title,
                "author_name":    entry.get("author_name", ""),
                "author_gender":  entry.get("author_gender", ""),
                "artist_name":    entry.get("artist_name", ""),
                "artist_gender":  entry.get("artist_gender", ""),
                "text":           entry.get("processed_content", "")
            })
        return reviews
    except (FileNotFoundError, json.JSONDecodeError) as err:
        print(f"[⚠] Could not load corpus file '{path}': {err}")
        return []


def strip_gold_separator(body):
    """FIX F18 (added; not in the original). The human-scored files are "Score: N", a blank line, a line of
    dashes, a blank line, then the review. The original evaluation and tuning code kept the line of dashes as the
    start of the review text; spaCy then segments the opening differently from the corpus copy of the same review,
    and 147 of the 300 reviews received a different score in evaluation than in corpus scoring. With the fix on,
    the dashes are removed, and the evaluated text is exactly the corpus text."""
    import re
    from corpus_analysis.config import fix_enabled
    return re.sub(r"\A-{3,}\s*", "", body) if fix_enabled("F18") else body
