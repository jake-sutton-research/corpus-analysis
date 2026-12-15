#!/usr/bin/env python3
"""
Fast script to count how many POS-tagged lemmas in the sampled reviews
contain non-zero, non-null sentiment values according to the custom lexicon.
"""
import os
import json
import glob
import re
import spacy
from corpus_analysis import paths

def load_lexicon(path):
    """
    Load lexicon from JSON, returning a dict mapping 'lemma_pos' -> float.
    """
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    lex = {}
    for e in entries:
        ns = e.get("new_score")
        if ns is not None:
            key = f"{e['token'].lower()}_{e['pos'].lower()}"
            lex[key] = float(ns)
    return lex


def extract_review_text(path):
    """
    Read a sampled review .txt, skip header, return review text.
    """
    with open(path, encoding="utf-8") as f:
        # Read until the delimiter '---' then return the rest
        content = f.read().split('---', 1)
        if len(content) == 2:
            return content[1].strip()
        return ''


def main():
    # Paths
    SAMPLE_DIR = paths.SAMPLED_TEXTS_DIR
    LEXICON_PATH = paths.LEXICON_CACHE_JSON

    # Load lexicon
    lexicon = load_lexicon(LEXICON_PATH)

    # Load spaCy model
    nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat", "entity_ruler"])

    total_tokens = 0
    matched_tokens = 0

    # Process each sampled review
    txt_paths = glob.glob(os.path.join(SAMPLE_DIR, "*.txt"))
    for path in txt_paths:
        text = extract_review_text(path)
        if not text:
            continue
        # Tokenize & annotate
        doc = nlp(text)
        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            lemma = tok.lemma_.lower()
            pos = tok.pos_.lower()
            key = f"{lemma}_{pos}"
            total_tokens += 1
            score = lexicon.get(key)
            if score is not None and score != 0.0:
                matched_tokens += 1

    # Output results
    print(f"Processed {len(txt_paths)} reviews")
    print(f"Total POS-tagged tokens: {total_tokens}")
    print(f"Tokens with non-zero lexicon sentiment: {matched_tokens}")
    if total_tokens > 0:
        pct = matched_tokens / total_tokens * 100
        print(f"Coverage: {pct:.2f}% of tokens")

if __name__ == "__main__":
    main()
