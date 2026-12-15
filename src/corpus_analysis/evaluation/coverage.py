#!/usr/bin/env python3
"""Coverage of the corpus by the lexicon or the mined vocabulary (was: coverage_tester.py).

Prints per-review coverage at thresholds 1/5/10/20, unique and token coverage by part of speech, shared adjectives
and adverbs across groups, and shows two histograms.  Run: python coverage_tester.py
"""
import json
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, Iterable, Set
import spacy
import matplotlib.pyplot as plt
from corpus_analysis import paths

# -------- Config --------
CORPUS_CACHE   = paths.CORPUS_CACHE_JSON
LEXICON_CACHE  = paths.LEXICON_CACHE_JSON     # option A (rows with token/pos)
MINING_JSON    = paths.CORPUS_MINING_JSON     # option B ({"adjectives":[...], "adverbs":[...], ...})
USE_LEXICON    = True                           # set False to use MINING_JSON
THRESHOLDS     = [1, 5, 10, 20]                 # review coverage cutoffs

# Canonical gender mapping
GENDER_MAP = {
    "FLINTA": "FLINTA",
    "FLINTA Group": "FLINTA",
    "Cisgender Man": "Cis-Male",
    "Male Group": "Cis-Male",
}

# -------- Helpers --------
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def mined_sets_from_lexicon(rows: Iterable[dict]) -> Dict[str, Set[str]]:
    out = defaultdict(set)
    for r in rows:
        pos = r.get("pos")
        tok = r.get("token")
        if pos in {"ADJ", "ADV", "NOUN", "VERB"} and tok:
            out[pos].add(tok)
    return out

def mined_sets_from_mining(mined: dict) -> Dict[str, Set[str]]:
    # mined["adjectives"] etc. entries are tuples/lists like (token, ...)
    return {
        "ADJ": {t[0] if isinstance(t, (list, tuple)) else t for t in mined.get("adjectives", [])},
        "ADV": {t[0] if isinstance(t, (list, tuple)) else t for t in mined.get("adverbs", [])},
        "NOUN": {t[0] if isinstance(t, (list, tuple)) else t for t in mined.get("nouns", [])},
        "VERB": {t[0] if isinstance(t, (list, tuple)) else t for t in mined.get("verbs", [])},
    }

def percent(n: int, d: int) -> float:
    return (n / d * 100.0) if d else 0.0

# -------- Main analysis --------
def analyze(corpus: dict, mined_sets: Dict[str, Set[str]]):
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "textcat"])  # keep tagger for POS/lemma

    total_reviews = 0
    matched_counts = []                       # distinct mined lemmas per review
    lemma_genders = {"ADJ": defaultdict(set), "ADV": defaultdict(set)}
    corpus_pos_uniq = defaultdict(set)        # unique lemmas seen in corpus by POS (restricted to tracked POS)
    matched_pos_uniq = defaultdict(set)       # unique lemmas that are in mined_sets
    corpus_token_counts = Counter()           # token counts by POS (restricted)
    matched_token_counts = Counter()
    adj_adv_counts = []                       # #matched ADJ+ADV tokens per review
    adj_adv_percent_per_review = []           # % matched among ADJ+ADV per review

    for _rid, data in corpus.items():
        text = (data.get("processed_content") or "").strip()
        g    = GENDER_MAP.get(data.get("artist_gender", ""), None)
        if not text or g is None:
            continue

        total_reviews += 1
        doc = nlp(text)
        seen_this_review = set()

        # one pass over tokens
        for tok in doc:
            if tok.is_punct or tok.is_space:
                continue
            lt = tok.lemma_.lower()
            pos = tok.pos_

            # track genders on ADJ/ADV lemmas
            if pos in ("ADJ", "ADV"):
                lemma_genders[pos][lt].add(g)

            # coverage + counts for tracked POS
            if pos in mined_sets:
                corpus_pos_uniq[pos].add(lt)
                corpus_token_counts[pos] += 1
                if lt in mined_sets[pos]:
                    matched_pos_uniq[pos].add(lt)
                    matched_token_counts[pos] += 1
                    seen_this_review.add(lt)

        matched_counts.append(len(seen_this_review))

        # per-review ADJ/ADV matched counts and %
        total_adj_adv   = sum(1 for t in doc if t.pos_ in ("ADJ", "ADV"))
        matched_adj_adv = sum(1 for t in doc if t.pos_ in ("ADJ", "ADV") and t.lemma_.lower() in mined_sets.get(t.pos_, set()))
        adj_adv_counts.append(matched_adj_adv)
        adj_adv_percent_per_review.append(percent(matched_adj_adv, total_adj_adv))

    # ---- Reporting ----
    print("REVIEW COVERAGE BY MATCHED-LEMMA THRESHOLD")
    for t in THRESHOLDS:
        cnt = sum(1 for m in matched_counts if m >= t)
        print(f"≥ {t:2d} matched lemmas: {cnt:5d} / {total_reviews} ({percent(cnt, total_reviews):.1f}%)")
    if total_reviews:
        avg = sum(matched_counts) / total_reviews
        print(f"Average matched lemmas/review: {avg:.2f}\n")

    # POS-level unique-lemma coverage
    print(f"{'POS':<8} | {'Unique Corpus':>13} | {'Unique Mined':>12} | {'% Covered':>9}")
    print("-" * 48)
    for pos in ("ADJ", "ADV", "NOUN", "VERB"):
        c = len(corpus_pos_uniq[pos])
        m = len(matched_pos_uniq[pos])
        print(f"{pos:<8} | {c:>13} | {m:>12} | {percent(m, c):>8.1f}%")
    print()

    # TOKEN-level coverage table
    dash_len = 8 + 3 + 12 + 3 + 14 + 3 + 15
    print(f"{'POS':<8} | {'Total Tokens':>12} | {'Matched Tokens':>14} | {'% Token Matched':>15}")
    print("-" * dash_len)
    for pos in ("ADJ", "ADV", "NOUN", "VERB"):
        tot = corpus_token_counts[pos]
        mtc = matched_token_counts[pos]
        print(f"{pos:<8} | {tot:>12} | {mtc:>14} | {percent(mtc, tot):>14.1f}%")
    print()

    # Shared adjectives/adverbs across both genders
    for pos in ("ADJ", "ADV"):
        shared = sum(1 for _lemma, genders in lemma_genders[pos].items() if {"FLINTA", "Cis-Male"} <= genders)
        print(f"Shared {pos.lower()} across both genders: {shared}")
    print()

    # Plots
    plt.figure()
    plt.hist(adj_adv_counts, bins=30)
    plt.title("Matched Adjective+Adverb Counts per Review")
    plt.xlabel("Number of matched adj/adv")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.hist(adj_adv_percent_per_review, bins=30)
    plt.title("Percentage of Adjective+Adverb Tokens Matched per Review")
    plt.xlabel("Percent matched (%)")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.show()

def main():
    corpus = load_json(CORPUS_CACHE)

    if USE_LEXICON and Path(LEXICON_CACHE).exists():
        lexicon_rows = load_json(LEXICON_CACHE)
        mined_sets = mined_sets_from_lexicon(lexicon_rows)
    else:
        mined = load_json(MINING_JSON)
        mined_sets = mined_sets_from_mining(mined)

    # Ensure all four POS keys exist (even if empty)
    for k in ("ADJ", "ADV", "NOUN", "VERB"):
        mined_sets.setdefault(k, set())

    analyze(corpus, mined_sets)

if __name__ == "__main__":
    main()
