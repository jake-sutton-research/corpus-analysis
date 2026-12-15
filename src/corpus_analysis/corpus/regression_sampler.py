#!/usr/bin/env python3
"""Select 300 reviews for human scoring (was: regression_sampler.py).

Stratified over 4 author-artist groups x 3 periods x 3 sentiment bands; within a stratum reviews are drawn with
weights 0.5 x token influence + 0.3 x uncertainty + 0.2 x rare-token flag; seed 42.
Run: python regression_sampler.py
"""
# impact_stratified_sample_cached.py
# Selects an optimal sample of RA reviews for human annotation
# by combining token‑influence, model uncertainty, tail‑coverage,
# and stratification by author/artist gender, time period, and sentiment.
# Caches tokenization and prints progress every 1% with ETA.
# Uses ceil for per‑stratum sizing, fills to exact N_TOTAL, and trims excess.

import os
import re
import json
import random
import pickle
import time
import math

import pandas as pd
import numpy as np
import spacy
from corpus_analysis import paths
from corpus_analysis.config import fix_enabled

# ─── CONFIG ─────────────────────────────────────────────────────────────────────
RA_CSV            = paths.RA_SENTIMENT_CSV
CORPUS_JSON       = paths.CORPUS_CACHE_JSON
LEXICON_JSON      = paths.LEXICON_CACHE_JSON
TOKENS_CACHE      = paths.TOKENS_CACHE_PKL
OUTPUT_SAMPLE_CSV = paths.IMPACT_SAMPLE_CSV
TEXT_FOLDER       = paths.SAMPLED_TEXTS_DIR

# sampling budget
N_TOTAL           = 300
RANDOM_SEED       = 42

# influence parameters
TAIL_FREQ_THRESH  = 10     # freq < threshold ⇒ tail token

# weight mixture (must sum to 1.0)
ALPHA             = 0.5    # influence
BETA              = 0.3    # uncertainty
GAMMA             = 0.2    # tail coverage

# spaCy settings
SPACY_MODEL       = "en_core_web_sm"
BATCH_SIZE        = 64
N_PROCESS         = 4  # number of worker processes for pipe()


def print_progress(stage, current, total, start_time):
    """Print progress every ~1% with elapsed and ETA."""
    if current % max(1, total // 100) == 0 or current == total:
        pct = current / total
        pct_display = int(pct * 100)
        elapsed = time.time() - start_time
        eta = (elapsed / pct * (1 - pct)) if pct > 0 else 0
        print(f"{stage}: {pct_display:>3}% complete. Elapsed {elapsed:.1f}s, ETA {eta:.1f}s")


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # ─── LOAD DATA ────────────────────────────────────────────────────────────────
    print("Loading data...")
    df = pd.read_csv(RA_CSV, parse_dates=["date"])
    raw = json.load(open(CORPUS_JSON, encoding="utf-8"))
    df["text"] = df["review_id"].map(lambda k: raw[k]["processed_content"])
    df["year"] = df["date"].dt.year
    print("Data loaded.")

    # ─── BUILD LEXICON SET ─────────────────────────────────────────────────────────
    lex_entries = json.load(open(LEXICON_JSON, encoding="utf-8"))
    lex_set = {
        f"{e['token'].lower()}_{e['pos'].lower()}"
        for e in lex_entries if e.get("new_score") is not None
    }

    # ─── TOKENIZATION WITH CACHING & PROGRESS ─────────────────────────────────────
    if os.path.exists(TOKENS_CACHE):
        print("Loading cached token lists...")
        with open(TOKENS_CACHE, "rb") as f:
            tokens_lp_list = pickle.load(f)
        if len(tokens_lp_list) != len(df):
            print("Cache size mismatch; re-tokenizing.")
            os.remove(TOKENS_CACHE)
            tokens_lp_list = None
    else:
        tokens_lp_list = None

    if tokens_lp_list is None:
        print("Tokenizing texts with spaCy...")
        nlp = spacy.load(
            SPACY_MODEL,
            disable=["parser", "ner", "textcat", "entity_ruler"]
        )
        texts = df["text"].tolist()
        docs = nlp.pipe(texts, batch_size=BATCH_SIZE, n_process=N_PROCESS)

        tokens_lp_list = []
        total = len(df)
        start = time.time()
        for i, doc in enumerate(docs, start=1):
            toks = [
                f"{tok.lemma_.lower()}_{tok.pos_.lower()}"
                for tok in doc
                if not tok.is_space and not tok.is_punct
            ]
            tokens_lp_list.append(toks)
            print_progress("Tokenization", i, total, start)

        with open(TOKENS_CACHE, "wb") as f:
            pickle.dump(tokens_lp_list, f)
        print("Tokenization complete and cached.")

    df["tokens_lp"] = tokens_lp_list

    # ─── COMPUTE TOKEN INFLUENCE SCORES ───────────────────────────────────────────
    print("Computing token influence scores...")
    start = time.time()
    tok_df = (
        df[["review_id", "compound", "tokens_lp"]]
        .explode("tokens_lp")
        .rename(columns={"tokens_lp": "token"})
    )
    stats = (
        tok_df
        .groupby("token", as_index=False)
        .agg(freq=("token", "size"),
             mean_compound=("compound", "mean"))
    )
    stats["influence"] = stats["freq"] * stats["mean_compound"].abs()
    stats["is_tail"]   = stats["freq"] < TAIL_FREQ_THRESH

    influence_map = stats.set_index("token")["influence"].to_dict()
    tail_map      = stats.set_index("token")["is_tail"].to_dict()
    print(f"Token influence computed in {time.time() - start:.1f}s.")

    # ─── PER‑REVIEW METRICS ───────────────────────────────────────────────────────
    print("Computing per-review metrics...")
    start = time.time()
    def compute_metrics(r):
        toks = r.tokens_lp
        infl = sum(influence_map.get(t, 0.0) for t in toks)
        unc  = 1.0 - abs(r.compound)
        tail = sum(1 for t in toks if tail_map.get(t, False))
        return pd.Series([infl, unc, tail])

    df[["influence_r","uncertainty_r","tail_count"]] = df.apply(compute_metrics, axis=1)
    print(f"Per-review metrics done in {time.time() - start:.1f}s.")

    # ─── SOCIAL STRATA LABELS ─────────────────────────────────────────────────────
    print("Labeling strata...")
    cis_male = ["Cisgender Man", "Male Group"]
    flinta   = ["FLINTA", "FLINTA Group"]
    def label_group(r):
        ag, artg = r.author_gender, r.artist_gender
        if ag == "Cisgender Man" and artg in cis_male: return "Cis→Cis"
        if ag == "Cisgender Man" and artg in flinta:   return "Cis→FLINTA"
        if ag == "FLINTA"        and artg in cis_male: return "FLINTA→Cis"
        if ag == "FLINTA"        and artg in flinta:   return "FLINTA→FLINTA"
        return np.nan

    df["group"] = df.apply(label_group, axis=1)
    df.dropna(subset=["group"], inplace=True)
    df["period"] = pd.qcut(df["year"], q=3, labels=["early","mid","recent"])
    quantiles = df.groupby("group", observed=False)["compound"].quantile([0.25,0.75]).unstack()
    def label_sentiment(r):
        q1, q3 = quantiles.loc[r.group,0.25], quantiles.loc[r.group,0.75]
        if r.compound < q1: return "negative"
        if r.compound > q3: return "positive"
        return "neutral"
    df["sentiment"] = df.apply(label_sentiment, axis=1)
    print("Strata labeled.")

    # ─── STRATIFIED SAMPLING ─────────────────────────────────────────────────────
    print("Sampling reviews for annotation...")
    start = time.time()
    N_stratum = math.ceil(N_TOTAL / (4 * 3 * 3))  # use ceiling
    strata = df.groupby(["group","period","sentiment"], observed=False)

    samples = []
    for idx, (key, sub) in enumerate(strata, start=1):
        infl_n = (sub["influence_r"] - sub["influence_r"].min()) / (
                 sub["influence_r"].max() - sub["influence_r"].min() + 1e-6
        )
        unc_n  = (sub["uncertainty_r"] - sub["uncertainty_r"].min()) / (
                 sub["uncertainty_r"].max() - sub["uncertainty_r"].min() + 1e-6
        )
        tail_flag = (sub["tail_count"] > 0).astype(float)
        weights    = ALPHA*infl_n + BETA*unc_n + GAMMA*tail_flag
        k          = min(N_stratum, len(sub))
        sampled    = sub.sample(n=k, weights=weights, random_state=RANDOM_SEED)
        samples.append(sampled)
        print_progress("Sampling strata", idx, len(list(strata)), start)

    sample_df = pd.concat(samples)
    if len(sample_df) > N_TOTAL:
        sample_df = sample_df.sample(n=N_TOTAL, random_state=RANDOM_SEED)
    if fix_enabled("F11"):
        # FIX F11: the original printed this message but never wrote the file.
        sample_df.to_csv(OUTPUT_SAMPLE_CSV, index=False)
    print(f"✅ Wrote {len(sample_df)} reviews to {OUTPUT_SAMPLE_CSV}")

    # ─── OUTPUT TXT FILES ────────────────────────────────────────────────────────
    os.makedirs(TEXT_FOLDER, exist_ok=True)
    for _, row in sample_df.iterrows():
        safe_id   = re.sub(r'[<>:"/\\|?*]', '_', row["review_id"])
        file_name = os.path.join(TEXT_FOLDER, safe_id + ".txt")
        with open(file_name, "w", encoding="utf-8") as f:
            f.write(row["text"])
    print(f"✅ Exported {len(sample_df)} text files to ./{TEXT_FOLDER}/")

if __name__ == "__main__":
    main()
