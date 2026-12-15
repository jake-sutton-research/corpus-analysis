"""Score the whole corpus with CustomVADER and write data/processed/ra_sentiment.csv.

main() is moved unchanged from review_analyser.py. In the original file main() was defined but never
called (running the file started tuning instead). The entry point below only makes it runnable:
    python -m corpus_analysis.sentiment.score_corpus
Note that this OVERWRITES data/processed/ra_sentiment.csv.
"""

import os
import re
import csv

from corpus_analysis.sentiment.custom_vader import (
    CustomVADER,
)
from corpus_analysis.sentiment.loaders import (
    load_corpus,
    load_lexicon,
    load_subject_nouns,
)
from corpus_analysis.sentiment.settings import (
    BATCH_SIZE,
    CORPUS_PATH,
    LEXICON_PATH,
    N_PROCESS,
    OUTPUT_CSV_PATH,
    SUBJECTS_PATH,
)

from corpus_analysis.config import fix_enabled

def main():
    lex_updates, mod_types = load_lexicon(LEXICON_PATH)
    subj_weights           = load_subject_nouns(SUBJECTS_PATH)
    corpus                 = load_corpus(CORPUS_PATH)
    analyzer = CustomVADER(
        lex_updates,
        mod_types,
        subj_weights
    )
    columns = [
        "review_id","date","title",
        "artist_name","artist_gender",
        "author_name","author_gender",
        "compound","pos","neg","neu","eval_sents"
    ]
    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
    with open(OUTPUT_CSV_PATH, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=columns)
        writer.writeheader()
        texts = [rev["text"] for rev in corpus]
        docs  = analyzer.nlp.pipe(texts, batch_size=BATCH_SIZE, n_process=N_PROCESS)
        n_written = 0  # FIX F10: count rows actually written (2025 reviews are skipped)
        for rev, doc in zip(corpus, docs):
            if "2025" in rev["date"]: continue
            n_written += 1
            name_tokens = {
                tok
                for name in (rev["artist_name"], rev["title"])
                if name
                for tok in re.findall(r"\w+", name)
                if len(tok) >= 3
            }
            out = analyzer.score_review(doc, name_tokens)
            writer.writerow({
                "review_id":     rev["id"],
                "date":          rev["date"],
                "title":         rev["title"],
                "artist_name":   rev["artist_name"],
                "artist_gender": rev["artist_gender"],
                "author_name":   rev["author_name"],
                "author_gender": rev["author_gender"],
                "compound":      out["compound"],
                "pos":           out["pos"],
                "neg":           out["neg"],
                "neu":           out["neu"],
                "eval_sents":    out["eval_sents"]
            })
    print(f"✅ Wrote {n_written if fix_enabled("F10") else len(corpus)} reviews to {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
