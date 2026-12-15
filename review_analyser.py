import os
import json
import re
import csv
import math
import spacy
import gc
import vaderSentiment.vaderSentiment as vs
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import numpy as np
from math import tanh, sqrt, log1p

_BASE_NEGATE = tuple(vs.NEGATE)
_BASE_BOOSTER = dict(vs.BOOSTER_DICT)
_BASE_SENTIMENT_LADEN_IDIOMS = dict(vs.SENTIMENT_LADEN_IDIOMS)
_BASE_SPECIAL_CASES = dict(vs.SPECIAL_CASES)

_BOOSTER_KEY_CACHE = None
def _build_booster_key_cache(nlp):
    cache = {}
    for lexeme, eff in _BASE_BOOSTER.items():
        doc = nlp(lexeme)
        if len(doc) > 1:
            cache[lexeme] = lexeme
        else:
            t = doc[0]
            cache[lexeme] = f"{t.lemma_.lower()}_{t.pos_.lower()}"
    return cache

# ─── PATHS & DEFAULTS ───────────────────────────────────────────────────────────
GLOBALS_PATH    = "cache/globals.json"
LEXICON_PATH    = "cache/lexicon_cache.json"
SUBJECTS_PATH   = "cache/subject_nouns.json"
CORPUS_PATH     = "cache/corpus_cache.json"
OUTPUT_CSV_PATH = "cache/ra_sentiment.csv"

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

# ─── LOAD OR INITIALIZE GLOBALS.JSON ───────────────────────────────────────────
def _load_globals(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    defaults = {
        "B_INCR":                       _DEFAULT_B_INCR,
        "B_DECR":                       _DEFAULT_B_DECR,
        "C_INCR":                       _DEFAULT_C_INCR,
        "N_SCALAR":                     _DEFAULT_N_SCALAR,
        "FIRST_PARAGRAPH_MULT":         _DEFAULT_FIRST_PARAGRAPH_MULT,
        "LAST_SENT_PARAGRAPH_MULT":     _DEFAULT_LAST_PARAGRAPH_MULT,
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
NEG_TOKEN_SCALAR             = abs(_globals.get("NEG_TOKEN_SCALAR", _DEFAULT_NEG_TOKEN_SCALAR))
POS_TOKEN_SCALAR             = abs(_globals.get("POS_TOKEN_SCALAR", _DEFAULT_POS_TOKEN_SCALAR))
NEG_TOKEN_ADJ                = abs(_globals.get("NEG_TOKEN_ADJ", _DEFAULT_NEG_TOKEN_ADJ))
POS_TOKEN_ADJ                = abs(_globals.get("POS_TOKEN_ADJ", _DEFAULT_POS_TOKEN_ADJ))
COMPOUND_ALPHA               = abs(_globals.get("COMPOUND_ALPHA", _DEFAULT_COMPOUND_ALPHA))
NEGATIVE_WEIGHT              = abs(_globals.get("NEGATIVE_WEIGHT", _DEFAULT_NEGATIVE_WEIGHT))
NEUTRAL_WEIGHT               = abs(_globals.get("NEUTRAL_WEIGHT", _DEFAULT_NEUTRAL_WEIGHT))
BIAS                         = abs(_globals.get("BIAS", _DEFAULT_BIAS))

# ─── OTHER CONSTANTS ───────────────────────────────────────────────────────────
SPACY_MODEL     = "en_core_web_sm"
SPACY_DISABLES  = ["ner","textcat","entity_ruler"]
BATCH_SIZE      = 32
N_PROCESS       = 1

# ─── LOADING FUNCTIONS ─────────────────────────────────────────────────────────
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

# ─── QUOTE SCANNER ─────────────────────────────────────────────────────────────
def find_outer_quotes(text):
    pairs = {
        '"':  '"',
        '“':  '”',
        '‘':  '’',
        '«':  '»',
        '‹':  '›',
        '„':  '“',
        '‚':  '‘',
        '「': '」',
        '『': '』',
        "'":  "'",
    }
    allowed_newlines_map = {
        '"': 1, '“': 1, '«': 1, '„': 1, '「': 1, '『': 1,
        '‘': 1, '‹': 1, '‚': 1,
        "'": 0,
    }
    max_sentences_map = {
        '"': None, '“': None, '«': None, '„': None, '「': None, '『': None,
        '‘': 1, '‹': 1, '‚': 1,
        "'": 1,
    }
    prime_chars = {"′", "″"}
    zw_chars = {"\u200B", "\u200C", "\u200D", "\uFEFF"}
    closer_follow_chars = set(" \t\r\n)}]>.,;:!?—–-…»”’\"([")
    elision_words = {
       "cuz","cos","coz","cause",
       "em","im","er",
       "n","nuff","nuffin","nother","nough","notherwise",
       "bout","round","gainst",
       "til","till",
       "tis","twas","twere","twill","twould","twixt","tween","tother",
       "hood","burbs","ole","ol",
       "cept","ceptin","specially","scuse","kay","sup","vent","ventually","preciate","splain","spose","parently","gree","lert","bove","boveboard",
       "midst","mong","mongst","pon","hind","hindhand","neath",
       "comin","goin","dancin","vibin","ravin","spinnin","droppin","bangin","rockin","mixn","rollin","bumpin","thumpin","kickin","pumpin","hittin","playin","slayin","trippin","ridin","smokin","wreckin","buzzin","flexin","groovin","slammin","shufflin","fuckin","blazin","glowin","chillin","drippin","workin","burnin","drummin","singin","shinin","jumpin","flowin","stompin","throbbin","smashin","blastin","bouncin",
       "eer","neer","oer","gi","ha","tisnt","twont","twarn",
       "lectro","tronica","phoria","scape"
    }
    numeric_disallow_after = {"error", "errors", "code", "codes", "status", "http", "httpstatus", "response"}
    max_ascii_single_window = 240
    orphan_restart_window = 120
    max_html_scan = 600
    n = len(text)
    known_tags = (
        "a|img|div|span|p|i|em|strong|br|hr|ul|ol|li|h[1-6]|table|tr|td|th|thead|tbody|tfoot|"
        "blockquote|pre|code|sup|sub|b|u|s|link|meta|script|style|head|body|html|title|"
        "video|audio|source|track|picture|figure|figcaption|iframe|object|embed|canvas|svg|"
        "path|g|circle|rect|line|polyline|polygon|use|clipPath|defs|symbol|form|input|select|"
        "option|optgroup|textarea|label|button|nav|main|section|article|aside"
    )
    open_known_re = re.compile(rf"<\s*(?:{known_tags})\b", re.IGNORECASE)
    close_tag_re = re.compile(r"</\s*[A-Za-z][A-Za-z0-9:-]*\s*>")
    open_attr_eq_re = re.compile(r"<\s*[A-Za-z][A-Za-z0-9:-]*\s+[^>]*=\s*[^>]*>")
    selfclose_re = re.compile(r"<\s*[A-Za-z][A-Za-z0-9:-]*\s*/\s*>")
    def _has_html_fragment(s):
        if "<" not in s or ">" not in s:
            return False
        if close_tag_re.search(s):
            return True
        if open_known_re.search(s):
            return True
        if open_attr_eq_re.search(s):
            return True
        if selfclose_re.search(s):
            return True
        return False
    def _is_word_ch(c):
        return c.isalnum() or c == "_"
    def _is_escaped(i):
        j, cnt = i - 1, 0
        while j >= 0 and text[j] == "\\":
            cnt += 1
            j -= 1
        return (cnt % 2) == 1
    def _skip_zw(j):
        while j < n and text[j] in zw_chars:
            j += 1
        return j
    def _scan_digits(j):
        while j < n and text[j].isdigit():
            j += 1
        return j
    def _scan_alpha_or_zw(j):
        while j < n and (text[j].isalpha() or text[j] in zw_chars):
            j += 1
        return j
    def _norm_slice(a, b):
        return "".join(c for c in text[a:b].strip().lower() if c not in zw_chars)
    def _next_line_end(idx):
        k = text.find("\n", idx + 1)
        return n if k == -1 else k
    def _gate_end_allow_newlines(start, max_newlines):
        pos = start + 1
        seen = 0
        while True:
            k = text.find("\n", pos)
            if k == -1:
                return n
            if k + 1 < n and text[k + 1] == "\n":
                return k
            seen += 1
            if seen > max_newlines:
                return k
            pos = k + 1
    def _find_within_boundary(needle, start, max_newlines):
        end = _gate_end_allow_newlines(start, max_newlines)
        return text.find(needle, start, end)
    def _next_nonzw_char(pos):
        j = pos
        while j < n and text[j] in zw_chars:
            j += 1
        return text[j] if j < n else ""
    def _next_nonspace(pos):
        j = pos
        while j < n and (text[j].isspace() or text[j] in zw_chars):
            j += 1
        return text[j] if j < n else ""
    def _prev_nonspace(pos):
        j = pos - 1
        while j >= 0 and (text[j].isspace() or text[j] in zw_chars):
            j -= 1
        return text[j] if j >= 0 else ""
    def _scan_norm_token_after(i):
        j = _scan_alpha_or_zw(i + 1)
        return _norm_slice(i + 1, j), j
    def _apos_starts_decade_or_year(i):
        if i + 1 >= n or not text[i + 1].isdigit():
            return False
        j = _scan_digits(i + 1)
        return (j - (i + 1)) == 2
    def _is_prime_like(i):
        ch = text[i]
        if ch in prime_chars:
            return True
        if ch not in {"'", '"'}:
            return False
        prev = text[i - 1] if i > 0 else ""
        nxt  = text[i + 1] if i + 1 < n else ""
        if prev.isdigit() and (nxt.isdigit() or nxt == " " or nxt == ch):
            return True
        if nxt.isdigit() and (prev.isdigit() or prev == ch):
            return True
        return False
    def _is_apostrophe_like(i):
        ch = text[i]
        if ch not in {"'", "’"}:
            return False
        prev = text[i - 1] if i > 0 else ""
        nxt  = text[i + 1] if i + 1 < n else ""
        if _is_word_ch(prev) and _is_word_ch(nxt):
            return True
        if _is_word_ch(prev) and not _is_word_ch(nxt):
            return True
        if not _is_word_ch(prev):
            if ch == "'" and _apos_starts_decade_or_year(i):
                return True
            if nxt.isalpha():
                j = _scan_alpha_or_zw(i + 1)
                token = _norm_slice(i + 1, j)
                if token in elision_words:
                    return True
            if nxt.lower() == "s":
                nxt2 = text[i + 2] if i + 2 < n else ""
                if not _is_word_ch(nxt2):
                    return True
        return False
    def _valid_single_closer_follow_chars(i):
        if i + 2 < n and text[i + 1] == "'" and text[i + 2].lower() == "s":
            return True
        nxt = text[i + 1] if i + 1 < n else "\n"
        if nxt.isspace() or nxt in closer_follow_chars:
            return True
        nn = _next_nonzw_char(i + 1)
        if nn == "" or nn.isspace() or nn in closer_follow_chars:
            return True
        return False
    def _numeric_inner_allowed(opener_i, closer_i):
        after_token, _ = _scan_norm_token_after(closer_i)
        return after_token not in numeric_disallow_after
    def _has_clear_single_closer_before_boundary(opener_i, allowed_newlines):
        if _apos_starts_decade_or_year(opener_i):
            return False
        par_end = _gate_end_allow_newlines(opener_i, allowed_newlines)
        gate_end = min(par_end, opener_i + max_ascii_single_window)
        i = opener_i + 1
        while i < gate_end:
            k1 = text.find("'", i, gate_end)
            k2 = text.find("’", i, gate_end)
            if k1 == -1 and k2 == -1:
                return False
            k = k1 if (k2 == -1 or (k1 != -1 and k1 < k2)) else k2
            ch_k = text[k]
            inner_norm = _norm_slice(opener_i + 1, k)
            if inner_norm.isdigit():
                if len(inner_norm) >= 3 and _numeric_inner_allowed(opener_i, k):
                    return True
                i = k + 1
                continue
            if _is_escaped(k):
                i = k + 1
                continue
            if inner_norm in elision_words or (inner_norm.isdigit() and len(inner_norm) == 2):
                i = k + 1
                continue
            if ch_k == "'":
                if k + 1 < gate_end and text[k + 1] == "'":
                    if k + 2 < gate_end and text[k + 2].lower() == "s":
                        return True
                    i = k + 2
                    continue
                if _valid_single_closer_follow_chars(k):
                    return True
                i = k + 1
                continue
            else:
                j = _skip_zw(k + 1)
                if j < gate_end and text[j] == "'":
                    j2 = _skip_zw(j + 1)
                    if j2 < gate_end and text[j2].lower() == "s":
                        return True
                i = k + 1
                continue
        return False
    def _prev_token(i):
        j = i - 1
        while j >= 0 and (text[j].isalnum() or text[j] in {"'", "’"}):
            j -= 1
        return text[j + 1:i]
    def _is_title_continuation_char(c):
        return (c.isalpha() and c.isupper()) or c.isdigit() or c in {"(", "[", "{"}
    def _is_inch_or_second_mark_inside(i, opener, closer, allowed_newlines):
        ch = text[i]
        if ch not in {'"', '”', "'", '’'}:
            return False
        if i == 0 or not text[i - 1].isdigit():
            return False
        if ch in {'"', '”'}:
            j = _find_within_boundary(closer, i + 1, allowed_newlines)
            if j == -1:
                return False
            if i + 1 < n and text[i + 1] == ch:
                return True
            token = _prev_token(i)
            if re.match(r"^\d+['’]\d+$", token or ""):
                return True
            if re.match(r"^\d+$", token or ""):
                nn = _next_nonspace(i + 1)
                if _is_title_continuation_char(nn):
                    return True
            return False
        nn = _next_nonspace(i + 1)
        if not nn.isdigit():
            return False
        j = _find_within_boundary(closer, i + 1, allowed_newlines)
        return j != -1
    def _closes_ascii_with_curly_possessive(i):
        if text[i] != "’":
            return False
        j = _skip_zw(i + 1)
        if j < n and text[j] == "'":
            j2 = _skip_zw(j + 1)
            if j2 < n and text[j2].lower() == "s":
                return True
        return False
    def _ascii_single_can_close_here(i, start):
        if i + 2 < n and text[i + 1] == "'" and text[i + 2].lower() == "s":
            return True
        return _valid_single_closer_follow_chars(i)
    def _possessive_after_any_single_closer(i, closer):
        if closer not in {"'", "’"}:
            return False
        ch = text[i]
        if ch not in {"'", "’"}:
            return False
        if i + 2 < n and text[i + 1] == "'" and text[i + 2].lower() == "s":
            return True
        j = _skip_zw(i + 1)
        if j < n and text[i] == "’" and text[j] == "'":
            j2 = _skip_zw(j + 1)
            if j2 < n and text[j2].lower() == "s":
                return True
        return False
    def _maybe_skip_doubled_inside(i, opener, closer, ch):
        if i + 1 < n and text[i + 1] == ch:
            if closer in {'"', '”'}:
                prev_ch = text[i - 1] if i > 0 else ""
                next_after_pair = text[i + 2] if i + 2 < n else ""
                boundary_before = (prev_ch.isalnum() or prev_ch in {'"', "'", '’', '”', ')', ']', '}'} )
                boundary_after = bool(next_after_pair) and (next_after_pair.isalnum() or next_after_pair in {"(", "[", "{", "“", "‘"})
                if boundary_before and boundary_after:
                    return None
                line_end = _next_line_end(i)
                later = text.find(closer, i + 2, line_end)
                if later != -1:
                    return i + 2
                return None
            else:
                prev_ch = text[i - 1] if i > 0 else ""
                next_after_pair = text[i + 2] if i + 2 < n else ""
                at_boundary = ((prev_ch.isalnum() or prev_ch in {")", "]", "}", '"', "”", "’"})
                               and (not next_after_pair or next_after_pair.isspace() or next_after_pair in closer_follow_chars))
                if at_boundary:
                    return None
                return i + 2
        return None
    def _has_viable_closer_any(opener_i, opener_ch, allowed_newlines):
        closer = pairs.get(opener_ch)
        if not closer:
            return False
        end = _gate_end_allow_newlines(opener_i, allowed_newlines)
        k = opener_i + 1
        while True:
            k = text.find(closer, k, end)
            if k == -1:
                return False
            if not _is_escaped(k):
                return True
            k += 1
    def _is_hard_sentence_break_at(i):
        return text[i] in ".!?"
    def _is_plausible_opener_at(i, ch):
        if ch == "'":
            if _is_escaped(i) or _is_prime_like(i) or _is_apostrophe_like(i) or _apos_starts_decade_or_year(i):
                return False
            return _has_clear_single_closer_before_boundary(i, allowed_newlines_map["'"])
        if ch == '"':
            if i > 0 and text[i - 1].isdigit():
                return False
            return _has_viable_closer_any(i, ch, allowed_newlines_map['"'])
        if ch in pairs and ch != "'":
            return _has_viable_closer_any(i, ch, allowed_newlines_map.get(ch, 1))
        return False
    res = []
    stack = []
    i = 0
    while i < n:
        ch = text[i]
        if ch == "<":
            nxt = text[i + 1] if i + 1 < n else ""
            if (not stack) and nxt and (nxt.isalpha() or nxt in {"/", "!", "?"}):
                j = i + 1
                tag_quote = None
                end_limit = min(n, i + 1 + max_html_scan)
                found_close = False
                while j < end_limit:
                    cj = text[j]
                    if tag_quote:
                        if cj == tag_quote and not _is_escaped(j):
                            tag_quote = None
                    else:
                        if cj in {'"', "'"} and not _is_escaped(j):
                            tag_quote = cj
                        elif cj == ">":
                            i = j + 1
                            found_close = True
                            break
                        elif cj == "\n":
                            break
                    j += 1
                if found_close:
                    continue
            i += 1
            continue
        if stack:
            opener, closer, start, max_sent, allow_nl, nl_seen, sent_seen = stack[-1]
            if ch == opener and _is_plausible_opener_at(i, ch) and ((i - start) > orphan_restart_window or sent_seen > 0):
                stack.pop()
                continue
        if stack and ch == stack[-1][1]:
            opener, closer, start, max_sent, allow_nl, nl_seen, sent_seen = stack[-1]
            if opener in {"'", "‘"} and closer in {"'", "’"} and ch in {"'", "’"}:
                prev = text[i - 1] if i > 0 else ""
                nnc = _next_nonzw_char(i + 1)
                if prev and _is_word_ch(prev) and nnc and _is_word_ch(nnc):
                    i += 1
                    continue
            if opener in {"'", "‘"} and closer in {"'", "’"} and ch in {"'", "’"}:
                token, _ = _scan_norm_token_after(i)
                if token in elision_words:
                    if token == "n":
                        left = _prev_nonspace(i)
                        j2 = _skip_zw(i + 1)
                        if j2 < n and text[j2].lower() == "n":
                            j3 = _skip_zw(j2 + 1)
                            if j3 < n and text[j3] in {closer, "'", "’"}:
                                right = _next_nonspace(j3 + 1)
                                if left.isalpha() and right.isalpha():
                                    i = j3 + 1
                                    continue
                    i += 1
                    continue
            if _possessive_after_any_single_closer(i, closer):
                stack.pop()
                if not stack:
                    span = text[start:i + 1]
                    if not _has_html_fragment(span):
                        res.append((start, i + 1, span))
                i += 1
                continue
            if _is_inch_or_second_mark_inside(i, opener, closer, allow_nl):
                i += 1
                continue
            if ch == "'" and opener == "'":
                if not _ascii_single_can_close_here(i, start):
                    i += 1
                    continue
            jump = _maybe_skip_doubled_inside(i, opener, closer, ch)
            if jump is not None:
                i = jump
                continue
            if _is_escaped(i):
                i += 1
                continue
            stack.pop()
            if not stack:
                span = text[start:i + 1]
                if not _has_html_fragment(span):
                    res.append((start, i + 1, span))
            i += 1
            continue
        if not stack and i + 1 < n and text[i + 1] == ch:
            if ch == '"':
                prev = text[i - 1] if i > 0 else ""
                if prev.isdigit():
                    i += 1
                    continue
                j2 = i
                while j2 < n and text[j2] == '"':
                    j2 += 1
                run = j2 - i
                if run >= 3:
                    i = j2
                    continue
                k = _find_within_boundary('""', i + 2, 0)
                if k != -1:
                    after_immediate  = text[i + 2] if i + 2 < n else ""
                    before_immediate = text[k - 1] if k - 1 >= 0 else ""
                    if after_immediate and not after_immediate.isspace() and before_immediate and not before_immediate.isspace():
                        span = text[i:k + 2]
                        if not _has_html_fragment(span):
                            res.append((i, k + 2, span))
                        i = k + 2
                        continue
                after_pair = text[i + 2] if i + 2 < n else ""
                if after_pair and (after_pair.isalnum() or after_pair in {'"', '“', '‘', "'", "(", "[", "{"}):
                    i += 1
                    continue
                i += 2
                continue
            if ch == "'":
                if i + 2 < n and text[i + 2].lower() == "s":
                    i += 2
                    continue
                j = i + 2
                word = []
                while j < n and text[j].isalpha():
                    word.append(text[j])
                    j += 1
                after_word = "".join(word)
                if after_word and after_word.lower() in elision_words and _has_clear_single_closer_before_boundary(i, allowed_newlines_map["'"]):
                    stack.append(("'", "'", i, max_sentences_map["'"], allowed_newlines_map["'"], 0, 0))
                    i += 1
                    continue
                i += 2
                continue
        if stack and stack[-1][0] == "'" and _closes_ascii_with_curly_possessive(i):
            opener, closer, start, *_rest = stack.pop()
            if not stack:
                span = text[start:i + 1]
                if not _has_html_fragment(span):
                    res.append((start, i + 1, span))
            i += 1
            continue
        if stack:
            opener, closer, start, max_sent, allow_nl, nl_seen, sent_seen = stack[-1]
            if ch == "\n":
                nl_seen += 1
                stack[-1] = (opener, closer, start, max_sent, allow_nl, nl_seen, sent_seen)
                if allow_nl is not None and nl_seen > allow_nl:
                    stack.pop()
                    continue
            if max_sent is not None and _is_hard_sentence_break_at(i):
                sent_seen += 1
                stack[-1] = (opener, closer, start, max_sent, allow_nl, nl_seen, sent_seen)
                if sent_seen > max_sent:
                    stack.pop()
                    continue
        if ch in prime_chars:
            i += 1
            continue
        if ch in {"'", "’"} and _is_apostrophe_like(i):
            i += 1
            continue
        if ch == "'":
            if _is_escaped(i) or _is_prime_like(i):
                i += 1
                continue
            if _apos_starts_decade_or_year(i):
                i += 1
                continue
            if _has_clear_single_closer_before_boundary(i, allowed_newlines_map["'"]):
                stack.append(("'", "'", i, max_sentences_map["'"], allowed_newlines_map["'"], 0, 0))
                i += 1
                continue
        if ch in pairs and ch != "'":
            allowed_nl = allowed_newlines_map.get(ch, 1)
            if not _has_viable_closer_any(i, ch, allowed_nl):
                i += 1
                continue
            if ch == '"' and i > 0 and text[i - 1].isdigit():
                i += 1
                continue
            stack.append((ch, pairs[ch], i, max_sentences_map.get(ch), allowed_nl, 0, 0))
            i += 1
            continue
        i += 1
    return res

# ─── CUSTOM VADER CLASS ────────────────────────────────────────────────────────
class CustomVADER(SentimentIntensityAnalyzer):
    def apply_custom_sentiment_scores(self, lexicon_override, modifier_overrides):
        vs.NEGATE = list(_BASE_NEGATE)
        vs.BOOSTER_DICT = dict(_BASE_BOOSTER)
        vs.SENTIMENT_LADEN_IDIOMS = dict(_BASE_SENTIMENT_LADEN_IDIOMS)
        vs.SPECIAL_CASES = dict(_BASE_SPECIAL_CASES)
        vs.B_INCR = B_INCR
        vs.B_DECR = B_DECR
        vs.N_SCALAR = N_SCALAR
        vs.C_INCR = C_INCR
        self.KEEP_RAW = {"not","no","never","least","but","sort","kind","of","without",
                         "doubt","so","this","at","very","or","nor","is","was","are"}
        for negator in vs.NEGATE:
            self.KEEP_RAW.add(negator)
        global _BOOSTER_KEY_CACHE
        if _BOOSTER_KEY_CACHE is None:
            _BOOSTER_KEY_CACHE = _build_booster_key_cache(self.nlp)
        custom_modifiers = {}
        for lexeme, eff in _BASE_BOOSTER.items():
            key = _BOOSTER_KEY_CACHE[lexeme]
            custom_modifiers[key] = vs.B_INCR if eff > 0 else vs.B_DECR
        modifier_overrides = modifier_overrides or {}
        for lemma_pos, eff in modifier_overrides.items():
            if "intensifier" in eff: custom_modifiers[lemma_pos] = vs.B_INCR
            elif "attenuator" in eff: custom_modifiers[lemma_pos] = vs.B_DECR
        vs.BOOSTER_DICT = custom_modifiers
        extra_negs = [lp for lp, eff in modifier_overrides.items() if "negator" in eff]
        vs.NEGATE = list(dict.fromkeys(list(_BASE_NEGATE) + extra_negs))
        self.custom_lexicon = bool(lexicon_override)
        if self.custom_lexicon:
            base_lex = dict(lexicon_override)
        else:
            base_lex = dict(self.lexicon)
        for key, eff in vs.BOOSTER_DICT.items():
            base_lex[key] = eff
        for key in vs.NEGATE:
            base_lex[key] = 0.0
        for key in self.KEEP_RAW:
            base_lex.setdefault(key, 0.0)
        scaled = {}
        for key, value in base_lex.items():
            if value == 0.0 or key in vs.BOOSTER_DICT or key in vs.NEGATE:
                scaled[key] = value
            else:
                if value < 0.0:
                    scaled[key] = max(-4.0, min(4.0, float(value * NEG_TOKEN_SCALAR) + NEG_TOKEN_ADJ))
                else:
                    scaled[key] = max(-4.0, min(4.0, float(value * POS_TOKEN_SCALAR) + POS_TOKEN_ADJ))
        self.lexicon = scaled
        
    def __init__(self, lexicon_override=None, modifier_overrides=None,
                 subject_weights=None, nlp=None):
        lexicon_override    = dict(lexicon_override) if lexicon_override else {}
        modifier_overrides  = dict(modifier_overrides) if modifier_overrides else {}
        subject_weights     = dict(subject_weights) if subject_weights else {}
        super().__init__()
        self.nlp = nlp if nlp is not None else spacy.load(
            SPACY_MODEL, disable=SPACY_DISABLES
        )
        self.apply_custom_sentiment_scores(lexicon_override, modifier_overrides)
        self.subject_weights    = subject_weights
        self.max_sent_mult      = ARTIST_BOOST * SUBJECT_BOOST * QUOTE_TITLE_BOOST * max(subject_weights.values(), default=1.0)
        self.max_sent_pos_mult  = max(FIRST_SENT_PARAGRAPH_MULT, LAST_SENT_PARAGRAPH_MULT)
        self.max_para_pos_mult  = max(FIRST_PARAGRAPH_MULT, LAST_PARAGRAPH_MULT)

    def polarity_scores(self, text, weighted_text=None):
        scores = {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0}
        if not weighted_text:
            scores.update(super().polarity_scores(text))
        else:
            total_weight = 0.0
            for text_region, weight in weighted_text:
                total_weight += weight
            if total_weight != 0:
                text_scores = super().polarity_scores(text)
                for text_region, weight in weighted_text:
                    region_scores = super().polarity_scores(text_region)
                    scores["neg"] += region_scores["neg"] * weight / total_weight
                    scores["pos"] += region_scores["pos"] * weight / total_weight
                baseline_mass = text_scores["pos"] + text_scores["neg"]
                weighted_mass = scores["pos"] + scores["neg"]
                diff = max(0.0, baseline_mass - weighted_mass)
                scores["neu"] = text_scores["neu"] + diff
            else:
                scores.update(super().polarity_scores(text))
        adjusted = NEGATIVE_WEIGHT*scores["neg"] + NEUTRAL_WEIGHT*scores["neu"] + 1e-6
        raw      = math.log((scores["pos"] + 1e-6) / adjusted)
        scores["compound"] = tanh(COMPOUND_ALPHA * (raw + BIAS))
        return scores

    def score_sentence(self, sent, name_tokens="", quote_spans=()):
        sentence_quotes = []
        unknown_quote, title_quote, short_quote, word_quote, passage_quote = 0, 1, 2, 3, 4
        for q0, q1, quote_text in quote_spans:
            if q1 <= sent.start_char or q0 >= sent.end_char:
                continue
            if q0 < sent.start_char or q1 > sent.end_char:
                passage_detected = True
            quote_words = []
            ii, nn = 0, len(quote_text)
            while ii < nn:
                while ii < nn and not quote_text[ii].isalnum():
                    ii += 1
                if ii >= nn:
                    break
                start_i = ii
                while ii < nn and quote_text[ii].isalnum():
                    ii += 1
                while ii < nn and quote_text[ii] in ("'", "’", "-"):
                    jj = ii + 1
                    if jj < nn and quote_text[jj].isalnum():
                        ii = jj + 1
                        while ii < nn and quote_text[ii].isalnum():
                            ii += 1
                    else:
                        break
                quote_words.append(quote_text[start_i:ii])
                continue
            n_quote_words = len(quote_words)
            if n_quote_words == 0:
                continue
            if QUOTE_TITLE_LEN_MIN <= n_quote_words <= QUOTE_TITLE_LEN_MAX:
                titleish = 0
                for tok in quote_words:
                    if tok.isdigit():
                        titleish += 1
                        continue
                    base = tok.replace("’", "").replace("'", "")
                    if base and base.isupper():
                        titleish += 1
                        continue
                    good = False
                    for part in tok.split("-"):
                        p = part.replace("’", "").replace("'", "")
                        if len(p) > 1 and p[0].isupper() and p[1:].islower():
                            good = True
                            break
                    if good:
                        titleish += 1
                title_case_ratio = titleish / n_quote_words
                if title_case_ratio >= TITLECASE_RATIO_THRESHOLD:
                    sentence_quotes.append((q0, q1, title_quote))
                    continue
                elif n_quote_words == 1:
                    sentence_quotes.append((q0, q1, word_quote))
                    continue
                else:
                    sentence_quotes.append((q0, q1, short_quote))
                    continue
            elif n_quote_words > QUOTE_TITLE_LEN_MAX:
                sentence_quotes.append((q0, q1, passage_quote))
                continue
            sentence_quotes.append((q0, q1, unknown_quote))
            continue
        included_quote_spans_typed = [(s, e, qt) for (s, e, qt) in sentence_quotes
                                      if qt not in (title_quote, unknown_quote)]
        def _quote_type_for_idx(tok_idx):
            for s0, e0, qt in included_quote_spans_typed:
                if s0 <= tok_idx < e0:
                    return qt
            return None
        regions = []
        current_is_quote = None
        current_qtype = None
        def _ensure_region(is_quote, qtype):
            nonlocal current_is_quote, current_qtype
            if current_is_quote is None or current_is_quote != is_quote or current_qtype != qtype:
                regions.append([is_quote, [], qtype])
                current_is_quote = is_quote
                current_qtype = qtype
            return regions[-1][1]
        sw = 1.0
        nw = 1.0
        qw = 1.0
        tokens_lp = []
        i = 0
        while i < len(sent):
            tok = sent[i]
            if tok.is_space or tok.is_punct:
                i += 1
                continue
            for start, end, quote_type in sentence_quotes:
                if start <= tok.idx < end:
                    if quote_type == title_quote:
                        qw = QUOTE_TITLE_BOOST
                        i += 1
                        break
                    elif quote_type == unknown_quote:
                        i += 1
                        break
            else:
                if nw == 1.0 and tok.text in name_tokens:
                    nw = ARTIST_BOOST
                text = tok.text.lower()
                qtype_here = _quote_type_for_idx(tok.idx)
                is_quote_region = qtype_here is not None
                region_buf = _ensure_region(is_quote_region, qtype_here)
                if (i + 1 < len(sent)) and sent[i + 1].text.lower() in {"'t", "n't"}:
                    combined = (tok.text + sent[i + 1].text).lower()
                    if combined in self.KEEP_RAW:
                        tokens_lp.append(combined)
                        region_buf.append(combined)
                    else:
                        lemma = tok.lemma_.lower()
                        pos   = tok.pos_.lower()
                        key   = f"{lemma}_{pos}" if self.custom_lexicon else combined
                        tokens_lp.append(key)
                        tokens_lp.append("not")
                        region_buf.append(key)
                        region_buf.append("not")
                    i += 2
                    continue
                if text == "'s" and tok.dep_ == "case":
                    i += 1
                    continue
                if text in self.KEEP_RAW:
                    tokens_lp.append(text)
                    region_buf.append(text)
                else:
                    lemma = tok.lemma_.lower()
                    pos   = tok.pos_.lower()
                    key   = f"{lemma}_{pos}" if self.custom_lexicon else text
                    tokens_lp.append(key)
                    region_buf.append(key)
                    if tok.dep_ in ("nsubj", "nsubjpass", "attr", "dobj", "ROOT") and tok.pos_ == "NOUN":
                        sw = max(sw, self.subject_weights.get(lemma, 1.0) * SUBJECT_BOOST)
                i += 1
        def _quote_type_multiplier(qtype, is_quote):
            if not is_quote:
                return 1.0
            if qtype == word_quote:
                return QUOTE_WORD_BOOST
            elif qtype == short_quote:
                return QUOTE_SHORT_BOOST
            elif qtype == passage_quote:
                return QUOTE_PASSAGE_BOOST
            else:
                return 1.0
        scores = None
        has_included_quotes = any(is_q for is_q, _, _ in regions)
        if has_included_quotes:
            weighted_text = []
            for is_q, toks, qtype in regions:
                if not toks:
                    continue
                weighted_text.append((" ".join(toks), float(len(toks)) * _quote_type_multiplier(qtype, is_q)))
            scores = self.polarity_scores(" ".join(tokens_lp), weighted_text=weighted_text)
        else:
            scores = self.polarity_scores(" ".join(tokens_lp))
        multi = (qw * sw * nw) / self.max_sent_mult
        return scores, len(tokens_lp), multi


    def score_review(self, doc, name_tokens=""):
        text = doc.text
        quote_spans = find_outer_quotes(text)
        para_offsets = [
            (m.start(), m.end())
            for m in re.finditer(r"(.*?)(?=(?:\r?\n\s*){2,}|\Z)", text, flags=re.DOTALL)
            if m.group(1).strip()
        ]
        n_paras = len(para_offsets)
        para_sent_counts = [0] * n_paras
        sents_by_para = {i: [] for i in range(n_paras)}
        for sent in doc.sents:
            sc = sent.start_char
            for i, (p0, p1) in enumerate(para_offsets):
                if p0 <= sc < p1:
                    sents_by_para[i].append(sent)
                    break
        para_totals   = [ {"compound":0.0, "pos":0.0, "neg":0.0, "neu":0.0} for _ in range(n_paras) ]
        para_weights  = [ 0.0 for _ in range(n_paras) ]
        para_averages = [ {"compound":0.0, "pos":0.0, "neg":0.0, "neu":0.0} for _ in range(n_paras) ]
        for i, sents_list in sents_by_para.items():
            scored = []
            for j, sent in enumerate(sents_list):
                scores, count, multi = self.score_sentence(sent, name_tokens, quote_spans)
                if count == 0:
                    continue
                if scores["pos"] != 0.0 or scores["neg"] != 0.0:
                    scored.append((j, sent, scores, count, multi))
            if not scored:
                continue
            first_j = scored[0][0]
            last_j  = scored[-1][0]
            for j, sent, scores, count, multi in scored:
                if first_j == last_j: sw = self.max_sent_pos_mult
                elif j == first_j: sw = FIRST_SENT_PARAGRAPH_MULT
                elif j == last_j: sw = LAST_SENT_PARAGRAPH_MULT
                else: sw = 1.0
                sw_norm = sw / self.max_sent_pos_mult
                w = count * sw_norm * multi
                for k in para_totals[i]: para_totals[i][k] += scores[k] * w
                para_weights[i] += w
                para_sent_counts[i] += 1
            if para_weights[i] > 0.0:
                para_averages[i] = {
                    k: para_totals[i][k] / para_weights[i]
                    for k in para_totals[i]
                }
        non_neutral = [
            idx for idx, avg in enumerate(para_averages)
            if avg["pos"] != 0.0 or avg["neg"] != 0.0
        ]
        if not non_neutral:
            return {**{"compound":0.0, "pos":0.0, "neg":0.0, "neu":0.0}, "eval_sents": 0}
        first_nz, last_nz = min(non_neutral), max(non_neutral)
        doc_totals  = {"compound":0.0, "pos":0.0, "neg":0.0, "neu":0.0}
        doc_weight  = 0.0
        total_meaningful_sents = 0
        for i in range(first_nz, last_nz + 1):
            pw = para_weights[i]
            if pw == 0.0:
                continue
            if first_nz == last_nz: pm = self.max_para_pos_mult
            elif i == first_nz: pm = FIRST_PARAGRAPH_MULT
            elif i == last_nz: pm = LAST_PARAGRAPH_MULT
            else: pm = 1.0
            para_multi = pm / self.max_para_pos_mult
            scaled_pw  = pw * para_multi
            for k in doc_totals: doc_totals[k] += para_averages[i][k] * scaled_pw
            doc_weight  += scaled_pw
            total_meaningful_sents += para_sent_counts[i]
        if doc_weight == 0.0:
            return {**doc_totals, "eval_sents": total_meaningful_sents}
        averaged = {k: doc_totals[k] / doc_weight for k in doc_totals}
        averaged["eval_sents"] = total_meaningful_sents
        def _fisher_weight_apply(s, eval_sents, k=0.30, m=13.5, a=2.425):
            c = np.clip(np.asarray(s, float), -0.999999, 0.999999)
            z = np.arctanh(c)
            w = 1.0 / (1.0 + np.exp(-(k*(np.asarray(eval_sents, float) - m))))
            return np.tanh(z * (a * w))
        def _magnitude_correction_apply(u0, p=0.66, a=0.66, beta=0.0):
            u0 = np.asarray(u0, float)
            inner = np.sign(u0) * (np.abs(u0) ** p)
            c = np.clip(inner, -0.999999, 0.999999)
            u_trans = np.tanh(a * np.arctanh(c))
            return np.clip((1.0 - beta) * u_trans + beta * u0, -1.0, 1.0)
        def _scale_calibration_apply(u):
            if u > 1.0: u = 1.0
            elif u < -1.0: u = -1.0
            x = abs(u)
            if x <= 0.333:
                x0 = 0.0
                a = 0.00000000
                b = 1.65002627
                c = -0.51157844
                d = -0.30174107
            elif x <= 0.667:
                x0 = 0.333
                a = 0.48199111
                b = 1.20839362
                c = 0.02212257
                d = -1.60110305
            else:
                x0 = 0.667
                a = 0.82794694
                b = 0.68944098
                c = -0.25712833
                d = -0.78815113
            dx = x - x0
            f = a + b*dx + c*(dx**2) + d*(dx**3)
            if f < 0.0: f = 0.0
            if f > 1.0: f = 1.0
            return (1.0 if u >= 0.0 else -1.0) * f
        weight_corrected = _fisher_weight_apply(averaged["compound"], averaged["eval_sents"])
        magnitude_corrected = _magnitude_correction_apply(weight_corrected)
        scale_corrected = _scale_calibration_apply(magnitude_corrected)
        averaged["compound"] = scale_corrected
        return averaged

# ─── MAIN EXECUTION ────────────────────────────────────────────────────────────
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
        for rev, doc in zip(corpus, docs):
            if "2025" in rev["date"]: continue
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
    print(f"✅ Wrote {len(corpus)} reviews to {OUTPUT_CSV_PATH}")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def plot_pred_vs_gold(y_true, y_pred, title="Model vs Human Scores"):
    """
    Scatter plot of model predictions vs human gold scores, with best-fit line.
    Both y_true and y_pred should already be scaled to [-1, 1].
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Fit simple linear regression for best-fit line
    model = LinearRegression()
    model.fit(y_pred.reshape(-1, 1), y_true)
    line_x = np.linspace(-1, 1, 200).reshape(-1, 1)
    line_y = model.predict(line_x)

    # Plot scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(y_pred, y_true, alpha=0.6, edgecolor="k", s=40)
    plt.plot(line_x, line_y, color="red", linewidth=2, label="Best fit")

    # Axes formatting
    plt.axhline(0, color="grey", linewidth=1, linestyle="--")
    plt.axvline(0, color="grey", linewidth=1, linestyle="--")
    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
    plt.xlabel("Model scores (compound)")
    plt.ylabel("Human gold scores (scaled)")
    plt.title(title)
    plt.legend()
    plt.gca().set_aspect("equal", adjustable="box")
    plt.show()

def quick_eval_main():
    """
    Run CustomVADER on the 300 gold-labelled reviews in ./gold_sampled_regression_texts
    and print:
      • Rank stats: Spearman’s ρ, Kendall’s τ-b, Pearson r
      • Error stats (on 0–10 scale): RMSE, MAE, R²
      • Doc-level saturation: % of docs with |compound| ≥ 0.95
      • Tie-rate: share of unordered doc pairs with |Δ compound| < 1e-4
      • Sentence-level saturation: % of meaningful sentences with |compound| ≥ 0.95
        + per-doc median & IQR of sentence saturation
    """
    import json, math, re, warnings
    from pathlib import Path

    import numpy as np
    from scipy.stats import spearmanr, kendalltau, pearsonr
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    # ── 1) Load configs/resources exactly like normal operation ─────────────
    lexicon, modifier_types = load_lexicon(LEXICON_PATH)
    subject_weights         = load_subject_nouns(SUBJECTS_PATH)
    analyser = CustomVADER(lexicon, modifier_types, subject_weights)

    # ── 2) Collect gold data + name_tokens via corpus cache ────────────────
    gold_dir = Path("gold_sampled_regression_texts")
    assert gold_dir.is_dir(), "Missing gold_sampled_regression_texts/"

    corpus         = load_corpus(CORPUS_PATH)
    corpus_by_slug = {rev["id"].split("::")[0]: rev for rev in corpus}

    gold_texts, gold_scores, gold_name_tokens = [], [], []

    for fn in sorted(gold_dir.glob("*.txt")):
        txt = fn.read_text(encoding="utf-8").strip()
        try:
            hdr, body = txt.split("\n\n", 1)
            score = float(hdr.split(":", 1)[1].strip())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[⚠] Could not parse {fn.name}: {e}")
            continue

        gold_texts.append(body.strip())
        gold_scores.append((score / 5.0) - 1.0)

        slug  = fn.name.split(".txt", 1)[0]  # "YYYY-MM-DD_slug"
        meta  = corpus_by_slug.get(slug, {})
        artist_name  = meta.get("artist_name", "")
        review_title = meta.get("title", "")

        # fallback to filename metadata if corpus miss
        if not artist_name and "__" in fn.name:
            parts = fn.name.split("__")
            if len(parts) >= 2 and " - " in parts[1]:
                artist_name, review_title = parts[1].split(" - ", 1)

        ntoks = {
            tok.lower()
            for name in (artist_name, review_title)
            if name
            for tok in re.findall(r"\w+", name)
            if len(tok) >= 3
        }
        gold_name_tokens.append(ntoks)

    y = np.array(gold_scores, dtype=np.float64)

    # ── 3) Run CustomVADER once over all reviews ───────────────────────────
    # Pipe to docs once so we can reuse for sentence-level diagnostics
    docs = list(analyser.nlp.pipe(gold_texts, batch_size=32, n_process=N_PROCESS))

    compounds   = []
    for ntoks, doc in zip(gold_name_tokens, docs):
        comp = analyser.score_review(doc, ntoks)["compound"]     # [-1, 1]
        compounds.append(comp)

    compounds  = np.asarray(compounds, dtype=np.float64)
    
    # ── 4) Rank & error statistics ─────────────────────────────────────────
    spearman_r, _ = spearmanr(y, compounds)
    # Prefer τ-b; fall back if SciPy version doesn’t support variant kwarg
    try:
        kendall_t, _ = kendalltau(y, compounds, variant="b")
    except TypeError:
        kendall_t, _ = kendalltau(y, compounds)
    pearson_r, _ = pearsonr(y, compounds)

    rmse = math.sqrt(mean_squared_error(y, compounds))
    mae  = mean_absolute_error(y, compounds)
    r2   = r2_score(y, compounds)

    def _neg_recall(y_true, y_pred, eps=0.1):
        m = (y_true < -eps)
        return float(np.mean(y_pred[m] < 0.0)) if m.any() else np.nan

    neg_recall = _neg_recall(y, compounds, eps=mae/2)

    def _pos_recall(y_true, y_pred, eps=0.1):
        m = (y_true > eps)
        return float(np.mean(y_pred[m] > 0.0)) if m.any() else np.nan

    pos_recall = _pos_recall(y, compounds, eps=mae/2)

    # ── 5) Doc-level saturation & tie-rate (on raw compounds) ──────────────
    saturation = float(np.mean(np.abs(compounds) >= 0.95))  # fraction of docs

    eps = 1e-4
    n = len(compounds)
    if n >= 2:
        diffs = np.abs(compounds[:, None] - compounds[None, :])
        tie_pairs   = int(np.count_nonzero(np.triu(diffs < eps, 1)))  # i<j only
        total_pairs = n * (n - 1) // 2
        tie_rate = tie_pairs / total_pairs
    else:
        tie_rate = 0.0

    # ── 6) Sentence-level saturation (meaningful sentences only) ───────────
    sent_sat_counts = []
    sent_meaningful_counts = []
    for ntoks, doc in zip(gold_name_tokens, docs):
        # reuse same quote detection as the scorer
        quote_spans = sorted(find_outer_quotes(doc.text), key=lambda t: (t[0], t[1]))
        sat = 0
        total = 0
        for sent in doc.sents:
            scores, tok_count, _ = analyser.score_sentence(sent, ntoks, quote_spans)
            if tok_count == 0:
                continue
            if scores["pos"] == 0.0 and scores["neg"] == 0.0:
                continue  # ignore purely neutral sentences
            total += 1
            if abs(scores["compound"]) >= 0.95:
                sat += 1
        sent_sat_counts.append(sat)
        sent_meaningful_counts.append(total)

    sent_sat_counts = np.asarray(sent_sat_counts, dtype=np.int32)
    sent_meaningful_counts = np.asarray(sent_meaningful_counts, dtype=np.int32)

    total_meaningful_sents = int(sent_meaningful_counts.sum())
    total_sat_sents = int(sent_sat_counts.sum())
    if total_meaningful_sents > 0:
        sentence_saturation = total_sat_sents / total_meaningful_sents
    else:
        sentence_saturation = 0.0

    # Per-doc distribution (ignore docs with 0 meaningful sentences)
    mask = sent_meaningful_counts > 0
    if mask.any():
        per_doc_rates = sent_sat_counts[mask] / sent_meaningful_counts[mask]
        q25, q50, q75 = np.quantile(per_doc_rates.astype(np.float64), [0.25, 0.50, 0.75])
    else:
        q25 = q50 = q75 = 0.0

    # ── 7) Report ──────────────────────────────────────────────────────────
    print("\n=== Quick evaluation on the 300 gold reviews ===")
    print(f"Spearman’s ρ : {spearman_r:7.4f}")
    print(f"Kendall  τ   : {kendall_t:7.4f}")
    print(f"Pearson   r  : {pearson_r:7.4f}")
    print(f"RMSE         : {rmse:7.4f}")
    print(f"MAE          : {mae:7.4f}")
    print(f"R²           : {r2:7.4f}")
    print(f"neg_recall   : {neg_recall:7.4f}")
    print(f"pos_recall   : {pos_recall:7.4f}")
    print(f"Saturation   : {100.0*saturation:6.2f}%  (|doc compound| ≥ 0.95)")
    print(f"Tie-rate     : {100.0*tie_rate:6.2f}%  (|Δ doc compound| < {eps})")
    print(f"Sentence-sat : {100.0*sentence_saturation:6.2f}%  (|sent compound| ≥ 0.95)")
    print(f" per-doc sat : median={100.0*q50:5.2f}%  IQR=[{100.0*q25:5.2f}%, {100.0*q75:5.2f}%]\n")

    # ── 8) Biggest disagreements ───────────────────────────────────────────
    diffs = np.abs(compounds - y)
    top_idx = np.argsort(diffs)[::-1][:10]

    print("Top 10 reviews with largest |human − model| differences:")
    for i in top_idx:
        slug = sorted(gold_dir.glob("*.txt"))[i].name
        human = y[i]
        model = compounds[i]
        print(f" {slug:35s}  human={human:+.3f}  model={model:+.3f}  Δ={model-human:+.3f}")

    plot_pred_vs_gold(gold_scores, compounds, title="Custom Model vs Human Scores")




    

def calibration():

    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from scipy.interpolate import PchipInterpolator

    # Optional plotting (only used if plot=True)
    import matplotlib.pyplot as plt

    def make_monotone_calibrator(
        compound_scores,
        human_scores,
        *,
        tau=0.20,          # keep sign-mismatch only if max(|r|,|g|) <= tau (near zero)
        beta=0.50,         # downweight kept mismatches
        K=25,              # number of isotonic bags
        jitter=0.05,       # FULL ±0.05 jitter (your label step width)
        eta=None,          # optional flip-noise shrinkage, e.g. 0.30 -> targets * 0.4
        add_tail_anchor=True,
        tail_x=0.98, tail_t=0.98,
        random_state=0,
        print_equations=True,
        grid_size=10,      # outputs grid_size intervals (nice and readable)
        plot=False,        # show plots of the learned mapping
        show=True          # call plt.show() if plotting
    ):
        """
        Fit a monotone, symmetry-preserving calibration for sentiment scores in [-1,1].
        Uses bagged isotonic regression on magnitudes with ±0.05 jitter + PCHIP smoothing.
        Anchors at (-1,-1), (0,0), (1,1) are enforced (via |r| anchors at 0->0 and 1->1, then sign).
        Prints piecewise cubic equations over a coarse grid; can also plot the mapping.

        Returns
        -------
        calibrate : callable
            Vectorized function mapping raw scores in [-1,1] to calibrated scores in [-1,1].
        f_mag : callable
            Magnitude-only mapping f:[0,1]->[0,1] (for inspection/plots).
        """

        r = np.asarray(compound_scores, dtype=float)
        g = np.asarray(human_scores, dtype=float)
        r = np.clip(r, -1.0, 1.0)
        g = np.clip(g, -1.0, 1.0)

        # Magnitudes & signs
        x = np.abs(r)
        t = np.abs(g)
        sr = np.sign(r)
        sg = np.sign(g)

        # Keep near-zero mismatches; drop confident sign conflicts
        mismatch = (sr != sg)
        keep = (~mismatch) | (np.maximum(x, t) <= float(tau))
        xk, tk, srk, sgk = x[keep], t[keep], sr[keep], sg[keep]

        # Weights: class balance (by gold sign) + consistency + confidence
        pos = (sgk > 0)
        neg = (sgk < 0)
        n_pos = int(pos.sum())
        n_neg = int(neg.sum())

        alpha_pos = 1.0
        alpha_neg = 1.0
        if n_pos > 0 and n_neg > 0:
            if n_pos > n_neg:
                alpha_neg = n_pos / n_neg
            elif n_neg > n_pos:
                alpha_pos = n_neg / n_pos

        w_class = np.where(pos, alpha_pos, np.where(neg, alpha_neg, 0.5))
        w_cons = np.where(srk == sgk, 1.0, float(beta))
        w_conf = 0.3 + 0.7 * np.minimum(xk, tk)
        w = w_class * w_cons * w_conf
        if not np.isfinite(w).all() or np.nanmax(w) == 0:
            w = np.ones_like(xk)

        # Optional label-flip shrinkage
        if eta is not None:
            tk = (1.0 - 2.0 * float(eta)) * tk
            tk = np.clip(tk, 0.0, 1.0)

        # Heavy anchors: 0->0 and 1->1 (full range usable)
        W = 100.0 * (np.median(w) if np.median(w) > 0 else 1.0)
        xa = [0.0, 1.0]
        ta = [0.0, 1.0]
        wa = [W, W]

        # Optional tail anchor to help extremes
        if add_tail_anchor and 0.0 < tail_x < 1.0:
            xa += [float(tail_x)]
            ta += [float(tail_t)]
            wa += [W / 2.0]

        X_fit = np.concatenate([xk, np.array(xa, dtype=float)])
        T_base = np.concatenate([tk, np.array(ta, dtype=float)])
        W_fit = np.concatenate([w,  np.array(wa, dtype=float)])

        # Coarse grid: grid_size+1 knots → grid_size cubic intervals
        grid = np.linspace(0.0, 1.0, grid_size + 1)
        preds = []
        rng = np.random.default_rng(int(random_state))

        for _ in range(int(K)):
            jittered = T_base.copy()
            n_data = tk.size
            jitter_noise = rng.uniform(-float(jitter), float(jitter), size=n_data)
            jittered[:n_data] = np.clip(jittered[:n_data] + jitter_noise, 0.0, 1.0)

            iso = IsotonicRegression(
                y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
            )
            iso.fit(X_fit, jittered, sample_weight=W_fit)
            preds.append(iso.predict(grid))

        y_avg = np.mean(preds, axis=0)

        # Strictly monotone, shape-preserving cubic Hermite spline
        f_smooth = PchipInterpolator(grid, y_avg, extrapolate=True)

        def f_mag(z):
            z = np.asarray(z, dtype=float)
            y = f_smooth(np.clip(z, 0.0, 1.0))
            return np.clip(y, 0.0, 1.0)

        def calibrate(r_):
            r_ = np.asarray(r_, dtype=float)
            return np.sign(r_) * f_mag(np.abs(np.clip(r_, -1.0, 1.0)))

        # ---- Print piecewise cubic equations ----
        if print_equations:
            print(f"\nFinal calibration mapping f(|r|): piecewise cubic with {grid_size} intervals")
            x_knots = f_smooth.x
            coeffs = f_smooth.c  # shape (4, n_intervals): rows [d, c, b, a]
            for i in range(len(x_knots) - 1):
                x0, x1 = x_knots[i], x_knots[i+1]
                d, c, b, a = coeffs[:, i]
                print(f"[{x0:.3f}, {x1:.3f}]: f(x) = "
                      f"{a:.8f} + {b:.8f}*(x-{x0:.3f}) "
                      f"+ {c:.8f}*(x-{x0:.3f})^2 "
                      f"+ {d:.8f}*(x-{x0:.3f})^3")

            print("\nApply sign symmetrically:  y_cal = sign(r) * f(|r|)")
            print("Anchors enforced: (-1,-1), (0,0), (1,1)")

        # ---- Optional plots (each as its own figure) ----
        if plot:
            # 1) Mapping curve f(|r|) vs |r|, with identity for reference
            xx = np.linspace(0.0, 1.0, 400)
            yy = f_mag(xx)
            plt.figure()
            plt.plot(xx, yy, label="f(|r|)")
            plt.plot(xx, xx, linestyle="--", label="identity")
            plt.title("Monotone calibration mapping on magnitudes")
            plt.xlabel("|r|")
            plt.ylabel("f(|r|)")
            plt.legend()
            if show: plt.show()

            # 2) Data check: gold magnitudes vs raw magnitudes (binned means) and f(|r|)
            #    (helps confirm we didn't over/under-smooth)
            bins = np.linspace(0.0, 1.0, grid_size + 1)
            inds = np.digitize(xk, bins) - 1
            bin_x = []
            bin_t = []
            for b in range(grid_size):
                mask = (inds == b)
                if np.any(mask):
                    bin_x.append(xk[mask].mean())
                    bin_t.append(tk[mask].mean())
            bin_x = np.array(bin_x); bin_t = np.array(bin_t)

            plt.figure()
            if bin_x.size > 0:
                plt.scatter(bin_x, bin_t, label="binned ⟨|gold|⟩", alpha=0.8)
            plt.plot(xx, yy, label="f(|r|)")
            plt.title("Calibration check: gold magnitudes vs mapping")
            plt.xlabel("|r| (raw)")
            plt.ylabel("|g| (gold)  /  f(|r|)")
            plt.legend()
            if show: plt.show()

        return calibrate, f_mag

    import numpy as np
    import itertools
    from dataclasses import dataclass
    from typing import Dict, Any, Iterable, Optional, Tuple

    # If you saved the function earlier, import it; otherwise paste its definition here.
    # from your_module import make_monotone_calibrator

    from sklearn.model_selection import KFold, GroupKFold

    def rmse(y_true, y_pred):
        y_true = np.asarray(y_true, float)
        y_pred = np.asarray(y_pred, float)
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @dataclass
    class GridResult:
        params: Dict[str, Any]
        mean_rmse: float
        std_rmse: float

    def run_param_grid_search(
        r: np.ndarray,
        g: np.ndarray,
        *,
        taus: Iterable[float] = (0.15, 0.20, 0.25),
        betas: Iterable[float] = (0.35, 0.50, 0.65),
        Ks: Iterable[int] = (10, 25, 50),
        fit_grid_sizes: Iterable[int] = (201, 401),  # internal spline knots (finer is safer)
        cv_folds: int = 5,
        groups: Optional[np.ndarray] = None,
        random_state: int = 42,
        eta: Optional[float] = None,     # keep None unless you want flip-noise shrinkage
        add_tail_anchor: bool = True,
        tail_x: float = 0.98,
        tail_t: float = 0.98,
    ) -> Tuple[GridResult, callable, callable]:
        """
        Grid-search over tau, beta, K, fit_grid_size to minimize CV RMSE.
        Returns (best_result, calibrate_fn, f_mag_fn) where the functions are refit on ALL data.
        """

        r = np.asarray(r, float)
        g = np.asarray(g, float)

        # Build cross-validation splitter
        if groups is not None:
            splitter = GroupKFold(n_splits=cv_folds)
            split_iter = splitter.split(r, g, groups=groups)
        else:
            splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            split_iter = splitter.split(r, g)

        # Materialize splits so we can reuse for all params
        splits = [(tr, va) for tr, va in split_iter]

        # Parameter grid
        param_grid = list(itertools.product(taus, betas, Ks, fit_grid_sizes))

        best: Optional[GridResult] = None

        for tau, beta, K, fit_grid in param_grid:
            fold_rmses = []

            for fold_idx, (tr, va) in enumerate(splits):
                r_tr, g_tr = r[tr], g[tr]
                r_va, g_va = r[va], g[va]

                # Different seed per fold for bagging, but deterministic overall
                seed = (random_state + 137 * fold_idx) % (2**31 - 1)

                calibrate, _ = make_monotone_calibrator(
                    r_tr, g_tr,
                    tau=tau,
                    beta=beta,
                    K=K,
                    jitter=0.05,             # full ±0.05 step
                    eta=eta,
                    add_tail_anchor=add_tail_anchor,
                    tail_x=tail_x,
                    tail_t=tail_t,
                    random_state=seed,
                    print_equations=False,
                    grid_size=fit_grid,      # INTERNAL fit grid (fine!)
                    plot=False
                )

                g_pred = calibrate(r_va)
                fold_rmses.append(rmse(g_va, g_pred))

            mean_rmse = float(np.mean(fold_rmses))
            std_rmse  = float(np.std(fold_rmses))

            result = GridResult(
                params={"tau": tau, "beta": beta, "K": K, "fit_grid_size": fit_grid},
                mean_rmse=mean_rmse,
                std_rmse=std_rmse
            )

            if (best is None) or (mean_rmse < best.mean_rmse - 1e-9) or \
               (abs(mean_rmse - best.mean_rmse) <= 1e-9 and std_rmse < best.std_rmse):
                best = result

        # Refit best model on ALL data; keep equations printed with a readable print grid (e.g., 10)
        calibrate_best, f_mag_best = make_monotone_calibrator(
            r, g,
            tau=best.params["tau"],
            beta=best.params["beta"],
            K=best.params["K"],
            jitter=0.05,
            eta=eta,
            add_tail_anchor=add_tail_anchor,
            tail_x=tail_x,
            tail_t=tail_t,
            random_state=random_state,
            print_equations=True,     # now print the final piecewise cubic
            grid_size=10,             # readable printed equations (10 intervals)
            plot=False
        )

        print("\n=== Best parameters (CV) ===")
        for k, v in best.params.items():
            print(f"{k}: {v}")
        print(f"CV mean RMSE: {best.mean_rmse:.6f}  (± {best.std_rmse:.6f})")

        return best, calibrate_best, f_mag_best

    """# r: model compound scores in [-1,1]
    # g: human gold scores in [-1,1], 0.05 steps
    # Optional: groups array (e.g., artist/release IDs) to prevent leakage
    best, calibrate, f_mag = run_param_grid_search(
        compounds, gold_scores,
        taus=(0.10,0.125,0.15,0.175,0.20),
        betas=(0,0.05,0.10),
        Ks=(25,30,35,50,60,75),
        fit_grid_sizes=(3,4,5,10),
        cv_folds=8,
        groups=None,           # or e.g. groups=artist_ids
        eta=None               # or try 0.25 / 0.30 in a separate run
    )

    # Apply best calibrator to all scores (or a test set)
    cal_compounds = calibrate(compounds)
    plot_pred_vs_gold(gold_scores, cal_compounds, title="Custom Model (Calibrated) vs Human Scores")"""



    # r: your model compound scores in [-1,1]
    # g: your human gold scores in [-1,1], stepped by 0.05
    calibrate, f_mag = make_monotone_calibrator(
        compounds, gold_scores,
        grid_size=3,       # prints 10 cubic segments
        jitter=0.05,       # full ±0.05 step jitter
        tau=0.15, beta=0.0,
        K=30,
        eta=0.0,          # or e.g. 0.30 if you want flip-noise shrinkage
        plot=True          # show the mapping + calibration check
    )

    # Calibrated scores
    cal_compounds = calibrate(compounds)
    
"""
    def _fisher_affine_fit(u_pred, y_true):
        u = np.clip(np.asarray(u_pred, float), -0.999999, 0.999999)
        y = np.clip(np.asarray(y_true, float), -0.999999, 0.999999)
        z_u = np.arctanh(u)
        z_y = np.arctanh(y)
        X = np.vstack([z_u, np.ones_like(z_u)]).T        # z_y ≈ s*z_u + b
        s, b = np.linalg.lstsq(X, z_y, rcond=None)[0]
        t = (b / s) if s != 0 else 0.0                   # since z_y = s*(z_u + t)
        return float(s), float(t)

    s, t = _fisher_affine_fit(compounds, gold_scores)
    print(s)
    print(t)
"""

def baseline_vader_eval_main():
    """
    Evaluate the default (unmodified) VADER on the 300 gold-labelled reviews in
    ./gold_sampled_regression_texts and print the same diagnostic stats as
    quick_eval_main(), for side-by-side comparison.

    Metrics reported:
      • Rank stats: Spearman’s ρ, Kendall’s τ-b, Pearson r
      • Error stats (on [-1, 1] target scale): RMSE, MAE, R²
      • Doc-level saturation: % of docs with |compound| ≥ 0.95
      • Tie-rate: share of unordered doc pairs with |Δ compound| < 1e-4
      • Sentence-level saturation: % of meaningful sentences with |compound| ≥ 0.95
        + per-doc median & IQR of sentence saturation
    """
    import math
    import warnings
    from pathlib import Path

    import numpy as np
    from scipy.stats import spearmanr, kendalltau, pearsonr
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    # ── 1) Collect gold data exactly like quick_eval_main() ─────────────────
    gold_dir = Path("gold_sampled_regression_texts")
    assert gold_dir.is_dir(), "Missing gold_sampled_regression_texts/"

    corpus         = load_corpus(CORPUS_PATH)
    corpus_by_slug = {rev["id"].split("::")[0]: rev for rev in corpus}

    gold_texts  = []
    gold_scores = []

    for fn in sorted(gold_dir.glob("*.txt")):
        txt = fn.read_text(encoding="utf-8").strip()
        try:
            hdr, body = txt.split("\n\n", 1)
            score = float(hdr.split(":", 1)[1].strip())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[⚠] Could not parse {fn.name}: {e}")
            continue

        gold_texts.append(body.strip())
        # Map human 0–10 to VADER-style [-1, 1]
        gold_scores.append((score / 5.0) - 1.0)

        # (We don't need name tokens for the baseline.)
        _ = corpus_by_slug.get(fn.name.split(".txt", 1)[0], {})

    y = np.asarray(gold_scores, dtype=np.float64)

    # ── 2) Run stock VADER over full documents ─────────────────────────────
    analyzer = SentimentIntensityAnalyzer()
    compounds = np.asarray(
        [analyzer.polarity_scores(text)["compound"] for text in gold_texts],
        dtype=np.float64
    )

    # ── 3) Rank & error statistics ─────────────────────────────────────────
    spearman_r, _ = spearmanr(y, compounds)
    try:
        kendall_t, _ = kendalltau(y, compounds, variant="b")
    except TypeError:
        kendall_t, _ = kendalltau(y, compounds)
    pearson_r, _ = pearsonr(y, compounds)

    rmse = math.sqrt(mean_squared_error(y, compounds))
    mae  = mean_absolute_error(y, compounds)
    r2   = r2_score(y, compounds)

    def _neg_recall(y_true, y_pred, eps=0.1):
        m = (y_true < -eps)
        return float(np.mean(y_pred[m] < 0.0)) if m.any() else np.nan

    neg_recall = _neg_recall(y, compounds)

    def _pos_recall(y_true, y_pred, eps=0.1):
        m = (y_true > eps)
        return float(np.mean(y_pred[m] > 0.0)) if m.any() else np.nan

    pos_recall = _pos_recall(y, compounds)

    # ── 4) Doc-level saturation & tie-rate ─────────────────────────────────
    saturation = float(np.mean(np.abs(compounds) >= 0.95))

    eps = 1e-4
    n = len(compounds)
    if n >= 2:
        diffs = np.abs(compounds[:, None] - compounds[None, :])
        tie_pairs   = int(np.count_nonzero(np.triu(diffs < eps, 1)))  # i<j only
        total_pairs = n * (n - 1) // 2
        tie_rate = tie_pairs / total_pairs
    else:
        tie_rate = 0.0

    # ── 5) Sentence-level saturation (baseline: plain sentence splits) ────
    nlp = spacy.load(SPACY_MODEL, disable=["ner", "textcat", "entity_ruler"])
    docs = list(nlp.pipe(gold_texts, batch_size=32, n_process=N_PROCESS))

    sent_sat_counts = []
    sent_meaningful_counts = []

    for doc in docs:
        sat = 0
        total = 0
        for sent in doc.sents:
            s = analyzer.polarity_scores(sent.text)
            # Count only non-neutral sentences the way quick_eval_main() does
            if s["pos"] == 0.0 and s["neg"] == 0.0:
                continue
            total += 1
            if abs(s["compound"]) >= 0.95:
                sat += 1
        sent_sat_counts.append(sat)
        sent_meaningful_counts.append(total)

    sent_sat_counts = np.asarray(sent_sat_counts, dtype=np.int32)
    sent_meaningful_counts = np.asarray(sent_meaningful_counts, dtype=np.int32)

    total_meaningful_sents = int(sent_meaningful_counts.sum())
    total_sat_sents = int(sent_sat_counts.sum())
    sentence_saturation = (
        total_sat_sents / total_meaningful_sents if total_meaningful_sents > 0 else 0.0
    )

    mask = sent_meaningful_counts > 0
    if mask.any():
        per_doc_rates = sent_sat_counts[mask] / sent_meaningful_counts[mask]
        q25, q50, q75 = np.quantile(per_doc_rates.astype(np.float64), [0.25, 0.50, 0.75])
    else:
        q25 = q50 = q75 = 0.0

    # ── 6) Report ──────────────────────────────────────────────────────────
    print("\n=== Baseline VADER evaluation on the 300 gold reviews ===")
    print(f"Spearman’s ρ : {spearman_r:7.4f}")
    print(f"Kendall  τ   : {kendall_t:7.4f}")
    print(f"Pearson   r  : {pearson_r:7.4f}")
    print(f"RMSE         : {rmse:7.4f}")
    print(f"MAE          : {mae:7.4f}")
    print(f"R²           : {r2:7.4f}")
    print(f"neg_recall   : {neg_recall:7.4f}")
    print(f"pos_recall   : {pos_recall:7.4f}")
    print(f"Saturation   : {100.0*saturation:6.2f}%  (|doc compound| ≥ 0.95)")
    print(f"Tie-rate     : {100.0*tie_rate:6.2f}%  (|Δ doc compound| < {eps})")
    print(f"Sentence-sat : {100.0*sentence_saturation:6.2f}%  (|sent compound| ≥ 0.95)")
    print(f" per-doc sat : median={100.0*q50:5.2f}%  IQR=[{100.0*q25:5.2f}%, {100.0*q75:5.2f}%]\n")

    plot_pred_vs_gold(gold_scores, compounds, title="VADER vs Human Scores")




def tune(
    # CV & data
    n_splits_outer: int = 5,
    n_splits_inner: int = 3,           # used if nested=True
    nested: bool = False,              # keep False unless you add inner tuning
    shuffle: bool = True,
    random_state: int = 82332,

    # Optuna
    n_trials: int = 120,
    multi_objective: bool = True,      # τ-b ↑, SignRecall ↑, RMSE ↓

    # Scalarized objective (used if multi_objective=False)
    w_tau: float = 1.0,
    w_rmse: float = 0.15,
    w_signrecall: float = 0.10,
    tie_rate_penalty: float = 0.02,    # gentle penalty if tie-rate > 0.20
    target_pred_std_frac: float = 0.50, # encourage using some variance
    var_reg_alpha: float = 0.01,

    # Ensemble
    ensemble_top_k: int = 5,

    # Quantile binning controls
    n_quantile_bins: int = 6,
    min_bin_size: int = 3,

    # Fallback fixed bins if quantiles degenerate
    y_bins_fallback: tuple = (-1.0, -0.25, 0.0, 0.25, 0.50, 1.01),
):
    """
    Global tuning for CustomVADER (NO calibration in this function).

    • Parameters are written to module-level globals (no kwargs into CustomVADER)
    • Single-threaded spaCy (n_process=1)
    • StratifiedKFold on quantile bins (handles skew, stable folds)
    • Multi-objective Optuna: maximize Kendall τ-b & Signselfclose_reall, minimize RMSE
    • Top-K ensemble for robust evaluation (averaged predictions)
    • Variance & tie-rate regularizers to avoid collapse
    • Saves Top-1 parameter set to GLOBALS_PATH (merged onto existing)
    """
    import gc, json, re, warnings, math, random
    from pathlib import Path
    import numpy as np
    from scipy.stats import spearmanr, kendalltau, pearsonr
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import optuna

    # ── Determinism ────────────────────────────────────────────────────────
    np.random.seed(random_state)
    random.seed(random_state)

    # ── Load existing globals for base / merge ────────────────────────────
    try:
        with open(GLOBALS_PATH, encoding="utf-8") as f:
            base_globals = json.load(f)
    except FileNotFoundError:
        base_globals = {}  # or call _load_globals if you have it

    # keys we manage (as module-level globals)
    PARAM_KEYS = [
        "COMPOUND_ALPHA", "NEGATIVE_WEIGHT", "NEUTRAL_WEIGHT", "BIAS",
        "NEG_TOKEN_SCALAR", "POS_TOKEN_SCALAR", "NEG_TOKEN_ADJ", "POS_TOKEN_ADJ",
        "B_INCR", "B_DECR", "C_INCR", "N_SCALAR",
        "FIRST_PARAGRAPH_MULT", "LAST_PARAGRAPH_MULT", "FIRST_SENT_PARAGRAPH_MULT", "LAST_SENT_PARAGRAPH_MULT",
        "QUOTE_WORD_BOOST", "QUOTE_SHORT_BOOST", "QUOTE_PASSAGE_BOOST",
        "QUOTE_TITLE_BOOST", "ARTIST_BOOST", "SUBJECT_BOOST",
        "QUOTE_TITLE_LEN_MIN", "QUOTE_TITLE_LEN_MAX",
        "QUOTE_TITLECASE_RATIO_THRESHOLD"
    ]

    # ── Helpers to apply/restore module globals cleanly ────────────────────
    def _apply_globals(param_overrides: dict):
        prev = {}
        g = globals()
        for k, v in param_overrides.items():
            prev[k] = g.get(k, None)
            g[k] = v
        return prev

    def _restore_globals(prev: dict):
        g = globals()
        for k, v in prev.items():
            if v is None and k in g:
                # was absent; remove if you want a clean state
                # but safer to just set back to None:
                g[k] = None
            else:
                g[k] = v

    # ── Search space: your globals with sensible bounds & sign constraints ─
    def suggest_params(trial):
        p = {}
        # Core polarity/magnitude
        p["COMPOUND_ALPHA"]            = trial.suggest_float("COMPOUND_ALPHA", 0.6, 0.8, step=0.01)
        p["NEUTRAL_WEIGHT"]            = trial.suggest_float("NEUTRAL_WEIGHT", 0.11, 0.25, step=0.01)
        p["NEGATIVE_WEIGHT"]           = trial.suggest_float("NEGATIVE_WEIGHT", 1.35, 1.55, step=0.01)
        p["BIAS"]                      = trial.suggest_float("BIAS", 0.01, 0.10, step=0.01)

        # Tokens
        p["POS_TOKEN_SCALAR"]          = trial.suggest_float("POS_TOKEN_SCALAR", 1.0, 2.0, step=0.1)
        p["NEG_TOKEN_SCALAR"]          = trial.suggest_float("NEG_TOKEN_SCALAR", 1.0, 2.0, step=0.1)
        p["POS_TOKEN_ADJ"]             = trial.suggest_float("POS_TOKEN_ADJ", 0.0, 2.0, step=0.1)
        p["NEG_TOKEN_ADJ"]             = trial.suggest_float("NEG_TOKEN_ADJ", 0.0, 2.0, step=0.1)

        # Attenuators/modifiers
        p["B_DECR_MAG"]                 = trial.suggest_float("B_DECR_MAG", 0.1, 1.2, step=0.1)
        p["B_DECR"]                     = -p["B_DECR_MAG"]
        p["N_SCALAR_MAG"]               = trial.suggest_float("N_SCALAR_MAG", 0.1, 2.4, step=0.1)
        p["N_SCALAR"]                   = -p["N_SCALAR_MAG"]
        p["B_INCR"]                     = trial.suggest_float("B_INCR", p["B_DECR"], p["B_DECR"])
        #p["C_INCR"]                    = -trial.suggest_float("C_INCR", 0.1, 1.2, step=0.1)

        # Structure/context
        p["FIRST_PARAGRAPH_MULT"]      = trial.suggest_float("FIRST_PARAGRAPH_MULT", 1.20, 1.50, step=0.01)
        p["LAST_PARAGRAPH_MULT"]       = trial.suggest_float("LAST_PARAGRAPH_MULT", 1.50, 1.70, step=0.01)
        p["FIRST_SENT_PARAGRAPH_MULT"] = trial.suggest_float("FIRST_SENT_PARAGRAPH_MULT", 0.95, 1.15, step=0.01)
        p["LAST_SENT_PARAGRAPH_MULT"]  = trial.suggest_float("LAST_SENT_PARAGRAPH_MULT", 1.30, 1.50, step=0.01)
        p["QUOTE_TITLE_BOOST"]               = trial.suggest_float("QUOTE_TITLE_BOOST", 1.11, 1.31, step=0.01)
        p["QUOTE_PASSAGE_BOOST"]               = trial.suggest_float("QUOTE_PASSAGE_BOOST", 0.5, 0.7, step=0.01)
        p["QUOTE_WORD_BOOST"]               = trial.suggest_float("QUOTE_WORD_BOOST", 0.85, 1.05, step=0.01)
        p["QUOTE_SHORT_BOOST"]               = trial.suggest_float("QUOTE_SHORT_BOOST", 0.90, 1.10, step=0.01)
        p["SUBJECT_BOOST"]             = trial.suggest_float("SUBJECT_BOOST", 1.30, 1.60, step=0.01)
        p["ARTIST_BOOST"]             = trial.suggest_float("ARTIST_BOOST", 1.55, 1.75, step=0.01)

        # Thresholds
        #p["QUOTE_TITLE_LEN_MIN"]       = trial.suggest_int("QUOTE_TITLE_LEN_MIN", 1, 2)
        #p["QUOTE_TITLE_LEN_MAX"]       = trial.suggest_int("QUOTE_TITLE_LEN_MAX", 3, 7)
        #p["QUOTE_TITLECASE_RATIO_THRESHOLD"] = trial.suggest_float("QUOTE_TITLECASE_RATIO_THRESHOLD", 0.2, 0.9)
        return p

    # ── Load gold data ─────────────────────────────────────────────────────
    GOLD_DIR = Path("gold_sampled_regression_texts")
    assert GOLD_DIR.is_dir(), "Missing folder gold_sampled_regression_texts/"

    corpus = load_corpus(CORPUS_PATH)
    slug2meta = {r["id"].split("::")[0]: r for r in corpus}

    gold_texts, gold_scores, gold_name_tokens = [], [], []
    for fn in sorted(GOLD_DIR.glob("*.txt")):
        content = fn.read_text(encoding="utf-8").strip()
        try:
            hdr, body = content.split("\n\n", 1)
            score_0_10 = float(hdr.split(":", 1)[1].strip())
        except Exception as e:
            warnings.warn(f"[⚠] Could not parse {fn.name}: {e}")
            continue
        gold_texts.append(body)
        gold_scores.append((score_0_10 / 5.0) - 1.0)  # map 0–10 → [-1,1]

        meta   = slug2meta.get(fn.stem, {})
        artist = meta.get("artist_name", "")
        title  = meta.get("title", "")
        toks = {
            tok.lower()
            for name in (artist, title) if name
            for tok in re.findall(r"\w+", name)
            if len(tok) >= 3
        }
        gold_name_tokens.append(toks)

    y = np.asarray(gold_scores, dtype=np.float64)
    n = len(y)
    assert n > 0, "No gold items loaded."

    # ── Resources & spaCy cache (single-threaded) ──────────────────────────
    lex, mods    = load_lexicon(LEXICON_PATH)
    subj_weights = load_subject_nouns(SUBJECTS_PATH)

    # One shared NLP to keep it fast and single-threaded
    shared = CustomVADER(lex, mods, subj_weights)  # builds nlp
    nlp = shared.nlp
    docs = list(nlp.pipe(gold_texts, batch_size=32, n_process=1))

    # ── Quantile bins for stratification ───────────────────────────────────
    def quantile_bins(y_vals, q=n_quantile_bins, min_size=min_bin_size):
        y_vals = np.asarray(y_vals, dtype=float)
        qs = np.linspace(0, 1, q + 1)
        edges = np.unique(np.quantile(y_vals, qs))
        bin_ids = np.digitize(y_vals, edges[1:-1], right=False)
        counts = np.bincount(bin_ids, minlength=max(1, len(edges) - 1))
        for b in range(len(counts)):
            if counts[b] > 0 and counts[b] < min_size:
                left = b - 1 if b > 0 else None
                right = b + 1 if b + 1 < len(counts) else None
                if left is not None and counts[left] > 0:
                    bin_ids[bin_ids == b] = left
                elif right is not None and counts[right] > 0:
                    bin_ids[bin_ids == b] = right
                counts = np.bincount(bin_ids, minlength=len(counts))
        return bin_ids

    y_quant_bins = quantile_bins(y, q=n_quantile_bins, min_size=min_bin_size)
    if len(np.unique(y_quant_bins)) < 2:
        y_quant_bins = np.digitize(y, y_bins_fallback, right=False)

    # ── CV splits: StratifiedKFold on quantile bins ────────────────────────
    skf_outer = StratifiedKFold(n_splits=n_splits_outer, shuffle=shuffle, random_state=random_state)
    outer_splits = list(skf_outer.split(np.zeros(len(y)), y_quant_bins))

    def gen_inner_splits(train_idx):
        bins_train = y_quant_bins[train_idx]
        skf_inner = StratifiedKFold(n_splits=n_splits_inner, shuffle=shuffle, random_state=random_state)
        return list(skf_inner.split(np.zeros(len(train_idx)), bins_train))

    # ── Metrics (with SignRecall) ──────────────────────────────────────────
    def _neg_recall(y_true, y_pred, eps=0.1):
        m = (y_true < -eps)
        return float(np.mean(y_pred[m] < 0.0)) if m.any() else np.nan

    def _pos_recall(y_true, y_pred, eps=0.1):
        m = (y_true > eps)
        return float(np.mean(y_pred[m] > 0.0)) if m.any() else np.nan

    def _sign_recall(y_true, y_pred, eps=0.1, b=0.5, p=1): #b=1 p=0 bal, b=0.0 p=1 acc
        nr = _neg_recall(y_true, y_pred, eps=eps)
        pr = _pos_recall(y_true, y_pred, eps=eps)
        if np.isfinite(nr) and np.isfinite(pr):
            return float((1 - b) * ((pr + nr) / 2) + b * (1 - abs(pr - nr)**p))
        return np.nan

    def metrics(y_true, y_pred):
        rho, _ = spearmanr(y_true, y_pred)
        try:
            tau, _ = kendalltau(y_true, y_pred, variant="b")
        except TypeError:
            tau, _ = kendalltau(y_true, y_pred)
        pear, _ = pearsonr(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae  = float(mean_absolute_error(y_true, y_pred))
        r2   = float(r2_score(y_true, y_pred))
        # tie-rate
        eps = 1e-4
        nloc = len(y_pred)
        if nloc >= 2:
            diffs = np.abs(y_pred[:, None] - y_pred[None, :])
            tie_pairs   = int(np.count_nonzero(np.triu(diffs < eps, 1)))
            total_pairs = nloc * (nloc - 1) // 2
            tie_rate = tie_pairs / total_pairs
        else:
            tie_rate = 0.0
        saturation = float(np.mean(np.abs(y_pred) >= 0.95))
        neg_r = _neg_recall(y_true, y_pred)
        pos_r = _pos_recall(y_true, y_pred)
        sign_r = _sign_recall(y_true, y_pred, eps=(mae/2), b=0.5, p=0.5) #2/3, 1/3
        return {
            "spearman": float(0.0 if not np.isfinite(rho) else rho),
            "kendall":  float(0.0 if not np.isfinite(tau) else tau),
            "pearson":  float(0.0 if not np.isfinite(pear) else pear),
            "rmse": rmse, "mae": mae, "r2": r2,
            "tie_rate": tie_rate, "saturation": saturation,
            "neg_recall": neg_r, "pos_recall": pos_r, "sign_recall": sign_r,
        }

    def variance_penalty(y_true, y_pred):
        std_y = float(np.std(y_true))
        std_target = target_pred_std_frac * std_y
        std_pred = float(np.std(y_pred))
        return max(0.0, (std_target - std_pred))

    # ── Evaluate a param set over outer folds (RAW, with global writes) ────
    def eval_params_over_outer(params):
        # Build full param set = base + trial overrides, but only PARAM_KEYS
        full_params = {k: base_globals.get(k, globals().get(k)) for k in PARAM_KEYS}
        full_params.update({k: v for k, v in params.items() if k in PARAM_KEYS})

        prev = _apply_globals(full_params)
        try:
            analyser = CustomVADER(lex, mods, subj_weights, nlp=nlp)
            raw = np.empty(n, dtype=np.float64)
            for i, (doc, toks) in enumerate(zip(docs, gold_name_tokens)):
                raw[i] = analyser.score_review(doc, toks)["compound"]

            fold_ms = []
            for (train_idx, test_idx) in outer_splits:
                y_test  = y[test_idx]
                y_pred  = raw[test_idx]
                m = metrics(y_test, y_pred)
                m["var_pen"] = variance_penalty(y_test, y_pred)
                # guard on extreme booster asymmetry
                b_ratio = abs(full_params["B_INCR"]) / (abs(full_params["B_DECR"]) + 1e-6) #################################
                m["booster_asym"] = b_ratio
                fold_ms.append(m)

            return {k: float(np.nanmean([fm[k] for fm in fold_ms])) for k in fold_ms[0].keys()}
        finally:
            _restore_globals(prev)

    def nested_eval(params):
        return eval_params_over_outer(params)

    # ── Optuna objective(s) ────────────────────────────────────────────────
    def objective_single(trial):
        params = suggest_params(trial)
        agg = nested_eval(params) if nested else eval_params_over_outer(params)

        for k, v in agg.items():
            trial.set_user_attr(k, float(v))

        if multi_objective:
            tau = agg["kendall"]
            sign_r = 0.0 if (agg["sign_recall"] is None or np.isnan(agg["sign_recall"])) else agg["sign_recall"]
            rmse = agg["rmse"]
            return tau, sign_r, rmse

        # scalarized alternative
        score = (w_tau * agg["kendall"]) - (w_rmse * agg["rmse"]) + (w_signrecall * (0.0 if np.isnan(agg["sign_recall"]) else agg["sign_recall"]))
        if agg["tie_rate"] > 0.20:
            score -= tie_rate_penalty * (agg["tie_rate"] - 0.20) / 0.80
        score -= var_reg_alpha * agg["var_pen"]
        if agg.get("booster_asym", 1.0) > 6.0:
            score -= 0.01 * (agg["booster_asym"] - 6.0)
        return float(score)

    # ── Run Optuna ─────────────────────────────────────────────────────────
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if multi_objective:
        sampler = optuna.samplers.NSGAIISampler(
            seed=None,
            population_size=20,
            crossover_prob=0.92,
            mutation_prob=1/23,
            swapping_prob=0.0,
            constraints_func=lambda t: [
                max(0.0, t.user_attrs.get("tie_rate",     0.0) - 0.05),   # discourage too many ties
                max(0.0, t.user_attrs.get("saturation",   0.0) - 0.05),   # cap extreme doc-level preds
                max(0.0, t.user_attrs.get("rmse",         0.0) - 0.75),   # RMSE must be ≤0.75
                max(0.0, t.user_attrs.get("mae",          0.0) - 0.60),   # MAE must be ≤0.60
                max(0.0, 0.10 - t.user_attrs.get("kendall",      0.0)),   # Kendall τ must be ≥0.10
                max(0.0, 0.15 - t.user_attrs.get("spearman",     0.0)),   # Spearman ρ must be ≥0.15
                max(0.0, 0.15 - t.user_attrs.get("pearson",      0.0)),   # Pearson r must be ≥0.15
                max(0.0, 0.60 - t.user_attrs.get("neg_recall",   0.0)),   # neg_recall must be ≥0.60
                max(0.0, 0.60 - t.user_attrs.get("pos_recall",   0.0)),   # pos_recall must be ≥0.60
                max(0.0, abs(t.user_attrs.get("pos_recall",   0.0) - t.user_attrs.get("neg_recall",   0.0)) - 0.20),
            ]
        )
        study = optuna.create_study(
            directions=["maximize", "maximize", "minimize"],
            sampler=sampler
            #study_name="custom_vader_search_2",
            #load_if_exists=True
        )
    else:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=random_state),
        )

    s = {k: base_globals.get(k, globals().get(k)) for k in PARAM_KEYS}
    study.enqueue_trial(s)

    study.optimize(objective_single, n_trials=n_trials, n_jobs=1,
            gc_after_trial=True, show_progress_bar=True)
    
    # ── Select best trials & build ensemble (RAW) ──────────────────────────
    def proxy_score(attrs):
        tau = attrs.get("kendall", 0.0)
        rmse = attrs.get("rmse", 9.9)
        sr   = attrs.get("sign_recall", 0.0)
        score = (w_tau * tau) - (w_rmse * rmse) + (w_signrecall * (0.0 if np.isnan(sr) else sr))
        if attrs.get("tie_rate", 0.0) > 0.20:
            score -= tie_rate_penalty * (attrs["tie_rate"] - 0.20) / 0.80
        score -= var_reg_alpha * attrs.get("var_pen", 0.0)
        return float(score)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert completed, "No completed trials."
    top_trials = sorted(completed, key=lambda t: proxy_score(t.user_attrs), reverse=True)[:max(1, ensemble_top_k)]
    best_params = top_trials[0].params

    print("\n🏆 Selection (top 3 shown):")
    for t in top_trials[:3]:
        ua = t.user_attrs
        print(f"  τ={ua.get('kendall',0):.3f}  RMSE={ua.get('rmse',9):.3f}  SignR={ua.get('sign_recall',0):.3f}  tie={ua.get('tie_rate',0):.3f}")

    # Build ensemble predictions: for each top trial, apply globals → score
    raw_preds_matrix = np.zeros((len(top_trials), n), dtype=np.float64)
    for a_idx, t in enumerate(top_trials):
        trial_params = t.params
        # convert to full param set (base + overrides)
        full_params = {k: base_globals.get(k, globals().get(k)) for k in PARAM_KEYS}
        # map MAG helpers to signed before apply
        if "B_DECR_MAG" in trial_params:
            trial_params = dict(trial_params)
            trial_params["B_DECR"] = -abs(trial_params["B_DECR_MAG"])
            trial_params.pop("B_DECR_MAG", None)
        if "N_SCALAR_MAG" in trial_params:
            trial_params["N_SCALAR"] = -abs(trial_params["N_SCALAR_MAG"])
            trial_params.pop("N_SCALAR_MAG", None)
        full_params.update({k: v for k, v in trial_params.items() if k in PARAM_KEYS})

        prev = _apply_globals(full_params)
        try:
            analyser = CustomVADER(lex, mods, subj_weights, nlp=nlp)
            for i, (doc, toks) in enumerate(zip(docs, gold_name_tokens)):
                raw_preds_matrix[a_idx, i] = analyser.score_review(doc, toks)["compound"]
        finally:
            _restore_globals(prev)

    raw_ensemble = np.mean(raw_preds_matrix, axis=0)

    # Evaluate ensemble over outer folds
    def eval_vector_over_outer(vec):
        fold_ms = []
        for (train_idx, test_idx) in outer_splits:
            y_test = y[test_idx]
            y_pred = vec[test_idx]
            m = metrics(y_test, y_pred)
            m["var_pen"] = variance_penalty(y_test, y_pred)
            fold_ms.append(m)
        return {k: float(np.nanmean([fm[k] for fm in fold_ms])) for k in fold_ms[0].keys()}

    print("\n📊 Ensemble (RAW, no calibration) across top-K params:")
    raw_metrics = eval_vector_over_outer(raw_ensemble)
    for k in ["spearman","kendall","pearson","rmse","mae","r2","neg_recall","pos_recall","sign_recall","tie_rate","saturation"]:
        print(f"  {k:>12s}: {raw_metrics[k]:.4f}")

    # ── Persist chosen Top-1 params (merge & write) ────────────────────────
    # normalize MAG helpers into signed values before saving
    bp = dict(best_params)
    if "B_DECR_MAG" in bp:
        bp["B_DECR"] = -abs(bp.pop("B_DECR_MAG"))
    if "N_SCALAR_MAG" in bp:
        bp["N_SCALAR"] = -abs(bp.pop("N_SCALAR_MAG"))
    # keep only recognized PARAM_KEYS
    bp = {k: v for k, v in bp.items() if k in PARAM_KEYS}

    merged = dict(base_globals)
    merged.update(bp)
    Path(GLOBALS_PATH).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\n💾 Saved {list(bp.keys())} to {GLOBALS_PATH}")

    # ── Final summary ──────────────────────────────────────────────────────
    print("\n=== FINAL SUMMARY (RAW ONLY) ===")

    # Helper: map trial.params to signed keys you actually care about
    def _normalize_params(p):
        q = dict(p)
        if "B_DECR_MAG" in q:
            q["B_DECR"] = -abs(q.pop("B_DECR_MAG"))
        if "N_SCALAR_MAG" in q:
            q["N_SCALAR"] = -abs(q.pop("N_SCALAR_MAG"))
        return q

    def _is_close(a, b, rtol=0.08, atol=1e-3):
        return abs(a - b) <= (atol + rtol * max(abs(a), abs(b)))

    # Show, for each PARAM_KEYS entry, up to 3 values that are *not* close to each other,
    # gathered from your already-computed `top_trials` (best-first order).
    print("Per-parameter: top-3 distinct values from best trials (not-close dedup):")
    for key in PARAM_KEYS:
        picked = []
        for t in top_trials:
            v = _normalize_params(t.params).get(key, None)
            if v is None:
                continue
            if not any(_is_close(v, u) for u in picked):
                picked.append(v)
            if len(picked) >= 3:
                break
        if picked:
            vals = " | ".join(f"{x:.6g}" for x in picked)
        else:
            vals = "(not tuned / absent)"
        print(f"  - {key}: {vals}")

    print("\nRaw ensemble (outer-CV mean):")
    for k in ["spearman","kendall","pearson","rmse","mae","r2","neg_recall","pos_recall","sign_recall","tie_rate","saturation"]:
        print(f"  {k:>12s}: {raw_metrics[k]:.4f}")

    return {
        "best_params": bp,
        "raw_metrics": raw_metrics,
        "study": study,
    }

if __name__ == "__main__":
    #quick_eval_main()

# ----------------------------------------------------------------------
    results = tune(
        # ── Cross-validation settings ──
        n_splits_outer=5,        # number of outer CV folds (3 for quicker test; use 5 for final runs)
        n_splits_inner=2,        # number of inner folds if nested=True (not used here since nested=False)
        nested=False,            # whether to do nested CV (False = just outer CV)
        shuffle=True,            # shuffle folds before splitting to avoid ordered bias
        random_state=1,          # seed for reproducibility (controls shuffling & Optuna sampler)

        # ── Optuna tuning settings ──
        n_trials=200,            # number of Optuna trials to run (small = smoke test; bigger = better search)
        multi_objective=True,    # True = optimize τ-b ↑, SignRecall ↑, RMSE ↓ jointly (via NSGA-II)
                                 # False = scalarized single-objective optimization

        # ── Scalarized objective weights (only used if multi_objective=False) ──
        w_tau=1.0,               # weight for Kendall’s τ-b correlation (higher = stronger ranking)
        w_rmse=0.25,             # weight for RMSE penalty (lower error = better)
        w_signrecall=0.75,        #1.1 weight for sign recall (balance between pos/neg detection)
        tie_rate_penalty=0.0,    # penalty if too many near-identical predictions (tie-rate > 20%)

        # ── Regularization controls ──
        target_pred_std_frac=0.50, # encourage model’s output std to be ≥ 50% of gold std (avoid collapse)
        var_reg_alpha=0.00,        # how strongly to penalize under-dispersed predictions

        # ── Ensemble settings ──
        ensemble_top_k=5,        # average predictions of top-K trials (robustness against noisy optima)

        # ── Quantile binning for stratified folds ──
        n_quantile_bins=6,       # number of quantile bins for stratified CV (handles skew)
        min_bin_size=3,          # minimum bin size; merges smaller bins to avoid empty folds

        # ── Fallback bins (if quantile bins degenerate) ──
        y_bins_fallback=(-1.0, -0.25, 0.0, 0.25, 0.50, 1.01),  
                                 # fixed bin edges in [-1,1] sentiment space
                                 # last edge 1.01 ensures gold=+1.0 doesn’t spill out of last bin
    )
    quick_eval_main()

