"""Analyser settings: file locations, the 25 tunable parameters with their built-in defaults,
loading of the parameter file, and spaCy pipeline constants.

Moved unchanged from review_analyser.py. As in the original, importing this module reads the parameter file
(data/config/globals.json) and creates it with the defaults if it does not exist.

Note: corpus_analysis.calibration.tuning.tune() changes parameters while it runs by rebinding the names
inside corpus_analysis.sentiment.custom_vader (the module that reads them), not the names in this module.
"""

import os
import json
from corpus_analysis import paths
from corpus_analysis.config import fix_enabled


GLOBALS_PATH    = paths.GLOBALS_JSON
LEXICON_PATH    = paths.LEXICON_CACHE_JSON
SUBJECTS_PATH   = paths.SUBJECT_NOUNS_JSON
CORPUS_PATH     = paths.CORPUS_CACHE_JSON
OUTPUT_CSV_PATH = paths.RA_SENTIMENT_CSV
_DEFAULT_B_INCR                       = 0.3
_DEFAULT_B_DECR                       = -0.3
_DEFAULT_C_INCR                       = 0.3
_DEFAULT_N_SCALAR                     = -0.7
_DEFAULT_FIRST_PARAGRAPH_MULT         = 1.2
_DEFAULT_LAST_PARAGRAPH_MULT          = 1.5
_DEFAULT_FIRST_SENT_PARAGRAPH_MULT    = 1.2
_DEFAULT_LAST_SENT_PARAGRAPH_MULT     = 1.3
_DEFAULT_ARTIST_BOOST                 = 2.0
_DEFAULT_SUBJECT_BOOST                = 1.2
_DEFAULT_QUOTE_WORD_BOOST             = 0.5
_DEFAULT_QUOTE_SHORT_BOOST            = 0.7
_DEFAULT_QUOTE_PASSAGE_BOOST          = 0.8
_DEFAULT_QUOTE_TITLE_BOOST            = 1.8
_DEFAULT_QUOTE_TITLE_LEN_MIN          = 1
_DEFAULT_QUOTE_TITLE_LEN_MAX          = 3
_DEFAULT_TITLECASE_RATIO_THRESHOLD    = 0.6
_DEFAULT_NEG_TOKEN_SCALAR             = 1.0
_DEFAULT_POS_TOKEN_SCALAR             = 1.0
_DEFAULT_NEG_TOKEN_ADJ                = 0.0
_DEFAULT_POS_TOKEN_ADJ                = 0.0
_DEFAULT_COMPOUND_ALPHA               = 1.11
_DEFAULT_NEGATIVE_WEIGHT              = 1.42
_DEFAULT_NEUTRAL_WEIGHT               = 0.09
_DEFAULT_BIAS                         = 0.0

def _load_globals(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    defaults = {
        "B_INCR":                       _DEFAULT_B_INCR,
        "B_DECR":                       _DEFAULT_B_DECR,
        "C_INCR":                       _DEFAULT_C_INCR,
        "N_SCALAR":                     _DEFAULT_N_SCALAR,
        "FIRST_PARAGRAPH_MULT":         _DEFAULT_FIRST_PARAGRAPH_MULT,
        # FIX F5: the original listed "LAST_SENT_PARAGRAPH_MULT" twice here, so LAST_PARAGRAPH_MULT was missing
        # from a newly created parameter file. Scores were never affected.
        ("LAST_PARAGRAPH_MULT" if fix_enabled("F5") else "LAST_SENT_PARAGRAPH_MULT"): _DEFAULT_LAST_PARAGRAPH_MULT,
        "FIRST_SENT_PARAGRAPH_MULT":    _DEFAULT_FIRST_SENT_PARAGRAPH_MULT,
        "LAST_SENT_PARAGRAPH_MULT":     _DEFAULT_LAST_SENT_PARAGRAPH_MULT,
        "ARTIST_BOOST":                 _DEFAULT_ARTIST_BOOST,
        "SUBJECT_BOOST":                _DEFAULT_SUBJECT_BOOST,
        "QUOTE_WORD_BOOST":             _DEFAULT_QUOTE_WORD_BOOST,
        "QUOTE_SHORT_BOOST":            _DEFAULT_QUOTE_SHORT_BOOST,
        "QUOTE_PASSAGE_BOOST":          _DEFAULT_QUOTE_PASSAGE_BOOST,
        "QUOTE_TITLE_BOOST":            _DEFAULT_QUOTE_TITLE_BOOST,
        "QUOTE_TITLE_LEN_MIN":          _DEFAULT_QUOTE_TITLE_LEN_MIN,
        "QUOTE_TITLE_LEN_MAX":          _DEFAULT_QUOTE_TITLE_LEN_MAX,
        "TITLECASE_RATIO_THRESHOLD":    _DEFAULT_TITLECASE_RATIO_THRESHOLD,
        "NEG_TOKEN_SCALAR":             _DEFAULT_NEG_TOKEN_SCALAR,
        "POS_TOKEN_SCALAR":             _DEFAULT_POS_TOKEN_SCALAR,
        "NEG_TOKEN_ADJ":                _DEFAULT_NEG_TOKEN_ADJ,
        "POS_TOKEN_ADJ":                _DEFAULT_POS_TOKEN_ADJ,
        "COMPOUND_ALPHA":               _DEFAULT_COMPOUND_ALPHA,
        "NEUTRAL_WEIGHT":               _DEFAULT_NEUTRAL_WEIGHT,
        "NEGATIVE_WEIGHT":              _DEFAULT_NEGATIVE_WEIGHT,
        "BIAS":                         _DEFAULT_BIAS
    }
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(defaults, f, indent=2)
        return defaults
    return {**defaults, **data}

_globals = _load_globals(GLOBALS_PATH)
B_INCR                       = abs(_globals.get("B_INCR", _DEFAULT_B_INCR))
B_DECR                       = -abs(_globals.get("B_DECR", _DEFAULT_B_DECR))
C_INCR                       = -abs(_globals.get("C_INCR", _DEFAULT_C_INCR))
if fix_enabled("F4"):
    # FIX F4: VADER adds C_INCR for capitalised positive words, so it must be positive. The original forced it negative.
    C_INCR = abs(_globals.get("C_INCR", _DEFAULT_C_INCR))
N_SCALAR                     = -abs(_globals.get("N_SCALAR", _DEFAULT_N_SCALAR))
FIRST_PARAGRAPH_MULT         = abs(_globals.get("FIRST_PARAGRAPH_MULT", _DEFAULT_FIRST_PARAGRAPH_MULT))
LAST_PARAGRAPH_MULT          = abs(_globals.get("LAST_PARAGRAPH_MULT", _DEFAULT_LAST_PARAGRAPH_MULT))
FIRST_SENT_PARAGRAPH_MULT    = abs(_globals.get("FIRST_SENT_PARAGRAPH_MULT", _DEFAULT_FIRST_SENT_PARAGRAPH_MULT))
LAST_SENT_PARAGRAPH_MULT     = abs(_globals.get("LAST_SENT_PARAGRAPH_MULT", _DEFAULT_LAST_SENT_PARAGRAPH_MULT))
ARTIST_BOOST                 = abs(_globals.get("ARTIST_BOOST", _DEFAULT_ARTIST_BOOST))
SUBJECT_BOOST                = abs(_globals.get("SUBJECT_BOOST", _DEFAULT_SUBJECT_BOOST))
QUOTE_WORD_BOOST             = abs(_globals.get("QUOTE_WORD_BOOST", _DEFAULT_QUOTE_WORD_BOOST))
QUOTE_SHORT_BOOST            = abs(_globals.get("QUOTE_SHORT_BOOST", _DEFAULT_QUOTE_SHORT_BOOST))
QUOTE_PASSAGE_BOOST          = abs(_globals.get("QUOTE_PASSAGE_BOOST", _DEFAULT_QUOTE_PASSAGE_BOOST))
QUOTE_TITLE_BOOST            = abs(_globals.get("QUOTE_TITLE_BOOST", _DEFAULT_QUOTE_TITLE_BOOST))
QUOTE_TITLE_LEN_MIN          = abs(_globals.get("QUOTE_TITLE_LEN_MIN", _DEFAULT_QUOTE_TITLE_LEN_MIN))
QUOTE_TITLE_LEN_MAX          = abs(_globals.get("QUOTE_TITLE_LEN_MAX", _DEFAULT_QUOTE_TITLE_LEN_MAX))
TITLECASE_RATIO_THRESHOLD    = abs(_globals.get("TITLECASE_RATIO_THRESHOLD", _DEFAULT_TITLECASE_RATIO_THRESHOLD))
if fix_enabled("F2"):
    # FIX F2: the parameter file and tune() call this value QUOTE_TITLECASE_RATIO_THRESHOLD; the original read only
    # TITLECASE_RATIO_THRESHOLD, so the tuned value was ignored and the built-in default was always used.
    TITLECASE_RATIO_THRESHOLD = abs(_globals.get("QUOTE_TITLECASE_RATIO_THRESHOLD", _globals.get("TITLECASE_RATIO_THRESHOLD", _DEFAULT_TITLECASE_RATIO_THRESHOLD)))
NEG_TOKEN_SCALAR             = abs(_globals.get("NEG_TOKEN_SCALAR", _DEFAULT_NEG_TOKEN_SCALAR))
POS_TOKEN_SCALAR             = abs(_globals.get("POS_TOKEN_SCALAR", _DEFAULT_POS_TOKEN_SCALAR))
NEG_TOKEN_ADJ                = abs(_globals.get("NEG_TOKEN_ADJ", _DEFAULT_NEG_TOKEN_ADJ))
POS_TOKEN_ADJ                = abs(_globals.get("POS_TOKEN_ADJ", _DEFAULT_POS_TOKEN_ADJ))
COMPOUND_ALPHA               = abs(_globals.get("COMPOUND_ALPHA", _DEFAULT_COMPOUND_ALPHA))
NEGATIVE_WEIGHT              = abs(_globals.get("NEGATIVE_WEIGHT", _DEFAULT_NEGATIVE_WEIGHT))
NEUTRAL_WEIGHT               = abs(_globals.get("NEUTRAL_WEIGHT", _DEFAULT_NEUTRAL_WEIGHT))
BIAS                         = abs(_globals.get("BIAS", _DEFAULT_BIAS))
SPACY_MODEL     = "en_core_web_sm"
SPACY_DISABLES  = ["ner","textcat","entity_ruler"]
BATCH_SIZE      = 32
N_PROCESS       = 1
