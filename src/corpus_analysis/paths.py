"""Every file and folder location used by the project, in one place.

All paths are relative to the working directory, exactly as in the original scripts:
run commands from the repository root. Values are plain strings because the original
code passes them to both ``os.path`` functions and ``pathlib.Path``.

Original location -> new location is listed next to each entry.
"""

# --- raw data ---------------------------------------------------------------
REVIEWS_DIR = "data/raw/reviews"                                  # was: reviews

# --- processed data -----------------------------------------------------------
GOLD_TEXTS_DIR = "data/processed/gold_sampled_regression_texts"   # was: gold_sampled_regression_texts
SAMPLED_TEXTS_DIR = "data/processed/sampled_regression_texts"     # was: sampled_regression_texts (not in repository)
CORPUS_CACHE_JSON = "data/processed/corpus_cache.json"            # was: cache/corpus_cache.json
CORPUS_MINING_JSON = "data/processed/corpus_mining.json"          # was: cache/corpus_mining.json
RA_SENTIMENT_CSV = "data/processed/ra_sentiment.csv"              # was: cache/ra_sentiment.csv
IMPACT_SAMPLE_CSV = "data/processed/impact_stratified_sample.csv" # was: cache/impact_stratified_sample.csv
AGGREGATE_CACHE_JSON = "data/processed/aggregate_cache.json"      # was: cache/aggregate_cache.json (used by no script)

# The labeller writes to one folder and the miner reads from another. This mismatch
# exists in the original code (gendered_reviews vs cache/gendered_reviews) and is kept.
GENDERED_REVIEWS_DIR_LABELLER = "data/processed/gendered_reviews" # was: gendered_reviews (not in repository)
GENDERED_REVIEWS_DIR_MINER = "data/cache/gendered_reviews"        # was: cache/gendered_reviews (not in repository)
from corpus_analysis.config import fix_enabled as _fix_enabled
if _fix_enabled("F8"):
    # FIX F8: read the labelled reviews from the folder the labeller writes to.
    GENDERED_REVIEWS_DIR_MINER = GENDERED_REVIEWS_DIR_LABELLER

# --- lexicon --------------------------------------------------------------------
LEXICON_CACHE_JSON = "data/lexicon/lexicon_cache.json"            # was: cache/lexicon_cache.json
VADER_CUSTOM_LEXICON_TXT = "data/lexicon/vader_custom_lexicon.txt"  # was: cache/vader_custom_lexicon.txt
SUBJECT_NOUNS_JSON = "data/lexicon/subject_nouns.json"            # was: cache/subject_nouns.json

# --- analyser parameters ----------------------------------------------------------
GLOBALS_JSON = "data/config/globals.json"                         # was: cache/globals.json
GLOBALS_OPTIMISED_JSON = "data/config/globals_optimised.json"     # was: cache/globals_optimised.json (used by no script)

# --- caches and logs ----------------------------------------------------------------
LABEL_CACHE_JSON = "data/cache/label_cache.json"                  # was: cache/label_cache.json
SCRAPE_CACHE_JSON = "data/cache/scrape_cache.json"                # was: cache/scrape_cache.json
TOKENS_CACHE_PKL = "data/cache/tokens_cache.pkl"                  # was: cache/tokens_cache.pkl
SKIPPED_REVIEWS_LOG = "data/cache/skipped_reviews.txt"            # was: cache/skipped_reviews.txt
SOFT_WARNINGS_LOG = "data/cache/soft_warnings.txt"                # was: cache/soft_warnings.txt

# --- results --------------------------------------------------------------------------
RESULTS_DIR = "results/reports"                                   # default --outdir; was: analysis_outputs
ORIGINAL_RESULTS_DIR = "results/original_run"                     # the committed analysis_outputs, never written to
