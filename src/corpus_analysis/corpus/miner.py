"""Build the cleaned corpus and mine it by part of speech (was: corpus_miner.py).

1. Builds data/processed/corpus_cache.json from the label cache and labelled reviews (HTML stripped, sentences split
   with NLTK, only sentences ending in . ! ? kept), or loads it if it exists.
2. Balances FLINTA and cis-male artist groups within each year by random down-sampling (not seeded, as in the original, unless CORPUS_ANALYSIS_SEED is set).
3. Lemmatises with spaCy and collects adjectives, adverbs, nouns, verbs and subject nouns that occur in both groups,
   with review counts, default VADER scores and up to five example sentences per group.
Writes data/processed/corpus_mining.json.  Run: python corpus_miner.py
"""
import os
import json
import random
from collections import defaultdict

import spacy
from bs4 import BeautifulSoup
from nltk.tokenize import sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from corpus_analysis import paths
from corpus_analysis.utils.seed import seed_from_env

# ---------------- Configuration ----------------
GENDER_CACHE_FILE  = paths.LABEL_CACHE_JSON
REVIEWS_FOLDER     = paths.GENDERED_REVIEWS_DIR_MINER
CORPUS_CACHE_FILE  = paths.CORPUS_CACHE_JSON
CORPUS_OUTPUT_FILE = paths.CORPUS_MINING_JSON


def main():
    seed_from_env()  # FIX F20: repeatable only if CORPUS_ANALYSIS_SEED is set; otherwise unseeded as before
    # ---------------- NLP Tools ----------------
    nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])
    vader = SentimentIntensityAnalyzer()

    # ---------------- Helper Functions ----------------
    def get_vader_score(word):
        """Return the VADER compound score for a single word, or None if missing."""
        if word in vader.lexicon:
            return vader.polarity_scores(word)["compound"]
        return None

    def create_sample_dict():
        """Initialize structure for storing example sentences by group."""
        return {"FLINTA": defaultdict(list), "Cis-Male": defaultdict(list)}

    # ---------------- Buckets for Mining ----------------
    adj_reviews          = defaultdict(set)
    adv_reviews          = defaultdict(set)
    noun_reviews         = defaultdict(set)
    verb_reviews         = defaultdict(set)
    subject_noun_reviews = defaultdict(set)

    adj_samples          = defaultdict(lambda: create_sample_dict())
    adv_samples          = defaultdict(lambda: create_sample_dict())
    noun_samples         = defaultdict(lambda: create_sample_dict())
    verb_samples         = defaultdict(lambda: create_sample_dict())
    subject_noun_samples = defaultdict(lambda: create_sample_dict())

    # ------------------ Load or Build Corpus ------------------
    if os.path.exists(CORPUS_CACHE_FILE):
        with open(CORPUS_CACHE_FILE, 'r', encoding='utf-8') as f:
            corpus = json.load(f)
        print(f"Loaded corpus from cache: {len(corpus)} reviews")
    else:
        corpus = {}
        with open(GENDER_CACHE_FILE, 'r', encoding='utf-8') as f:
            label_cache = json.load(f)

        for key, details in label_cache.items():
            parts = key.split("::")
            if len(parts) != 3:
                continue

            filename = parts[0]
            filepath = os.path.join(REVIEWS_FOLDER, filename)
            if not os.path.exists(filepath):
                continue

            # Read and split metadata
            with open(filepath, 'r', encoding='utf-8') as rf:
                file_text = rf.read()
            sections = file_text.split("\n\n---\n\n")
            if len(sections) != 2:
                continue

            # Strip HTML
            review_html   = sections[1].strip()
            clean_content = BeautifulSoup(review_html, 'html.parser').get_text()

            # Extract valid sentences
            paragraphs = [p.strip() for p in clean_content.split("\n\n") if p.strip()]
            processed_paragraphs = []
            for para in paragraphs:
                sents = sent_tokenize(para)
                valid = [s for s in sents if s.strip() and s.strip()[-1] in ".!?"]
                if valid:
                    processed_paragraphs.append(" ".join(valid))

            if not processed_paragraphs:
                continue

            joined_review = "\n\n".join(processed_paragraphs)

            # Add to corpus
            corpus[key] = {
                "author_name":      parts[2],
                "author_gender":    details[0],
                "artist_name":      details[1],
                "artist_gender":    details[2],
                "processed_content": joined_review
            }

        # Cache corpus
        with open(CORPUS_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(corpus, f, indent=2)
        print(f"Built corpus and saved to {CORPUS_CACHE_FILE}: {len(corpus)} reviews")

    # ------------- Stratified Sampling by Year & Gender -------------
    group_flinta  = {}
    group_cismale = {}
    for doc_id, data in corpus.items():
        review_id     = doc_id.split("::")[0]
        year          = review_id[:4]
        artist_gender = data.get("artist_gender", "")

        if artist_gender in {"FLINTA", "FLINTA Group"}:
            group_flinta.setdefault(year, []).append((doc_id, data))
        elif artist_gender in {"Cisgender Man", "Male Group"}:
            group_cismale.setdefault(year, []).append((doc_id, data))

    sampled_reviews = []
    for year in sorted(group_flinta):
        flinta   = group_flinta.get(year, [])
        cismale  = group_cismale.get(year, [])
        if not flinta or not cismale:
            continue

        n_f = len(flinta)
        n_c = len(cismale)
        if n_c > n_f:
            sampled_c = random.sample(cismale, n_f)
            sampled_f = flinta
        elif n_c < n_f:
            sampled_f = random.sample(flinta, n_c)
            sampled_c = cismale
        else:
            sampled_f, sampled_c = flinta, cismale

        sampled_reviews.extend(sampled_f)
        sampled_reviews.extend(sampled_c)

    print(f"Total reviews after stratified sampling: {len(sampled_reviews)}")

    # Map each review to its group
    review_group = {}
    for doc_id, data in sampled_reviews:
        rid = doc_id.split("::")[0]
        ag  = data.get("artist_gender", "")
        if ag in {"FLINTA", "FLINTA Group"}:
            review_group[rid] = "FLINTA"
        elif ag in {"Cisgender Man", "Male Group"}:
            review_group[rid] = "Cis-Male"

    # ---------------- POS-based Mining ----------------
    texts = [data["processed_content"] for _, data in sampled_reviews]
    ids   = [doc_id.split("::")[0]       for doc_id, _ in sampled_reviews]

    print("Processing reviews with spaCy pipe...")
    for i, (doc, review_id) in enumerate(zip(nlp.pipe(texts, batch_size=32), ids)):
        if i and i % 100 == 0:
            print(f"Processed {i} reviews...")

        for sent in doc.sents:
            sent_text = sent.text.strip()
            for token in sent:
                if token.is_punct or token.is_space or token.like_num:
                    continue
                lemma = token.lemma_.lower()
                pos   = token.pos_
                if token.ent_type_ or pos == "PROPN":
                    continue

                grp = review_group.get(review_id)
                if not grp:
                    continue

                if pos == "ADJ":
                    adj_reviews[lemma].add(review_id)
                    adj_samples[lemma][grp][review_id].append(sent_text)
                elif pos == "ADV":
                    adv_reviews[lemma].add(review_id)
                    adv_samples[lemma][grp][review_id].append(sent_text)
                elif pos == "NOUN":
                    noun_reviews[lemma].add(review_id)
                    noun_samples[lemma][grp][review_id].append(sent_text)
                elif pos == "VERB":
                    verb_reviews[lemma].add(review_id)
                    verb_samples[lemma][grp][review_id].append(sent_text)

                if token.dep_ in {"nsubj", "nsubjpass"} and pos == "NOUN":
                    subject_noun_reviews[lemma].add(review_id)
                    subject_noun_samples[lemma][grp][review_id].append(sent_text)

    # Helper to compile final output
    def prepare_output(word_dict, sample_dict, pos=None):
        output = []
        for word, reviews in word_dict.items():
            samples = sample_dict.get(word, {})

            fl_ids = list(samples.get("FLINTA", {}))
            cm_ids = list(samples.get("Cis-Male", {}))

            n_flinta = len(fl_ids)
            n_cismale = len(cm_ids)
            if n_flinta < 1 or n_cismale < 1:
                continue
        
            score   = get_vader_score(word)
            ex      = {"FLINTA": [], "Cis-Male": []}

            for rid in random.sample(fl_ids, min(5, n_flinta)):
                ex["FLINTA"].append(random.choice(samples["FLINTA"][rid]))

            for rid in random.sample(cm_ids, min(5, n_cismale)):
                ex["Cis-Male"].append(random.choice(samples["Cis-Male"][rid]))

            output.append((word, len(reviews), score, ex))

        return sorted(output, key=lambda x: -x[1])

    # Compile and save results
    results = {
        "adjectives":    prepare_output(adj_reviews,          adj_samples, pos="ADJ"),
        "adverbs":       prepare_output(adv_reviews,          adv_samples, pos="ADV"),
        "nouns":         prepare_output(noun_reviews,         noun_samples, pos="NOUN"),
        "verbs":         prepare_output(verb_reviews,         verb_samples, pos="VERB"),
        "subject_nouns": prepare_output(subject_noun_reviews, subject_noun_samples, pos="SUBJ_NOUN")
    }

    with open(CORPUS_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print("Done! Output saved to corpus_mining.json")

    print("\nSummary of unique words (appearing in ≥1 FLINTA & ≥1 Cis‑Male):")
    print(f"Adjectives:     {len(results['adjectives'])}")
    print(f"Adverbs:        {len(results['adverbs'])}")
    print(f"Nouns:          {len(results['nouns'])}")
    print(f"Verbs:          {len(results['verbs'])}")
    print(f"Subject Nouns:  {len(results['subject_nouns'])}")


if __name__ == "__main__":
    main()
