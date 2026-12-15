"""The custom VADER analyser.

CustomVADER extends vaderSentiment's SentimentIntensityAnalyzer with the custom lemma_pos lexicon,
token scaling, modifier handling, quotation typing and weighting, artist-name and subject-noun boosts,
sentence- and paragraph-position weighting, the custom compound formula, and the fixed calibration chain
(Fisher weighting, magnitude correction, cubic scale calibration) inside score_review().

Moved unchanged from review_analyser.py. The class reads the tunable parameters as module-level names of THIS module;
they are imported from corpus_analysis.sentiment.settings at import time. tune() rebinds them here.
"""

import re
import math
import spacy
import vaderSentiment.vaderSentiment as vs
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import numpy as np
from math import tanh

from corpus_analysis.sentiment.quotes import (
    find_outer_quotes,
)
from corpus_analysis.config import fix_enabled

_FIX_F1 = fix_enabled("F1")  # modifiers act through VADER's look-back
_FIX_F3 = fix_enabled("F3")  # case-insensitive name matching
from corpus_analysis.sentiment.settings import (
    ARTIST_BOOST,
    BIAS,
    B_DECR,
    B_INCR,
    COMPOUND_ALPHA,
    C_INCR,
    FIRST_PARAGRAPH_MULT,
    FIRST_SENT_PARAGRAPH_MULT,
    LAST_PARAGRAPH_MULT,
    LAST_SENT_PARAGRAPH_MULT,
    NEGATIVE_WEIGHT,
    NEG_TOKEN_ADJ,
    NEG_TOKEN_SCALAR,
    NEUTRAL_WEIGHT,
    N_SCALAR,
    POS_TOKEN_ADJ,
    POS_TOKEN_SCALAR,
    QUOTE_PASSAGE_BOOST,
    QUOTE_SHORT_BOOST,
    QUOTE_TITLE_BOOST,
    QUOTE_TITLE_LEN_MAX,
    QUOTE_TITLE_LEN_MIN,
    QUOTE_WORD_BOOST,
    SPACY_DISABLES,
    SPACY_MODEL,
    SUBJECT_BOOST,
    TITLECASE_RATIO_THRESHOLD,
)

_BASE_NEGATE = tuple(vs.NEGATE)
_BASE_BOOSTER = dict(vs.BOOSTER_DICT)
_BASE_SENTIMENT_LADEN_IDIOMS = dict(vs.SENTIMENT_LADEN_IDIOMS)
_BASE_SPECIAL_CASES = dict(vs.SPECIAL_CASES)
# Standard VADER constants as they were when this module was first imported (used by restore_standard_vader).
_BASE_B_INCR, _BASE_B_DECR, _BASE_C_INCR, _BASE_N_SCALAR = vs.B_INCR, vs.B_DECR, vs.C_INCR, vs.N_SCALAR


def restore_standard_vader():
    """FIX F12 helper: undo the changes CustomVADER makes inside the vaderSentiment package, so that a standard
    SentimentIntensityAnalyzer created afterwards behaves as standard VADER regardless of what ran before."""
    vs.NEGATE = list(_BASE_NEGATE)
    vs.BOOSTER_DICT = dict(_BASE_BOOSTER)
    vs.SENTIMENT_LADEN_IDIOMS = dict(_BASE_SENTIMENT_LADEN_IDIOMS)
    vs.SPECIAL_CASES = dict(_BASE_SPECIAL_CASES)
    vs.B_INCR, vs.B_DECR, vs.C_INCR, vs.N_SCALAR = _BASE_B_INCR, _BASE_B_DECR, _BASE_C_INCR, _BASE_N_SCALAR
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
        if _FIX_F1:
            # FIX F1 (second part): words in KEEP_RAW reach VADER in raw form ("very", "so"), but the booster table
            # above is keyed by lemma_pos ("very_adv"), so those intensifiers could never match. Register the raw
            # form as well, with the same increment.
            for lexeme, eff in _BASE_BOOSTER.items():
                if lexeme in self.KEEP_RAW:
                    custom_modifiers[lexeme] = vs.B_INCR if eff > 0 else vs.B_DECR
        vs.BOOSTER_DICT = custom_modifiers
        extra_negs = [lp for lp, eff in modifier_overrides.items() if "negator" in eff]
        vs.NEGATE = list(dict.fromkeys(list(_BASE_NEGATE) + extra_negs))
        self.custom_lexicon = bool(lexicon_override)
        if self.custom_lexicon:
            base_lex = dict(lexicon_override)
        else:
            base_lex = dict(self.lexicon)
        if not _FIX_F1:
            # Original behaviour: intensifiers, attenuators, negators and the raw-form words are inserted into the
            # lexicon. VADER only looks back at preceding words that are NOT in the lexicon, so this insertion
            # made negation and intensification inert (docs/fixes.md, F1).
            for key, eff in vs.BOOSTER_DICT.items():
                base_lex[key] = eff
            for key in vs.NEGATE:
                base_lex[key] = 0.0
            for key in self.KEEP_RAW:
                base_lex.setdefault(key, 0.0)
        else:
            # FIX F1: keep modifier words out of the sentiment lexicon so that VADER's look-back applies
            # B_INCR / B_DECR / N_SCALAR to the following sentiment word. A modifier that also carries a
            # sentiment score in the custom lexicon is removed from the lexicon for the same reason.
            for key in list(vs.BOOSTER_DICT) + list(vs.NEGATE):
                base_lex.pop(key, None)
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
        _names_lc = {t.lower() for t in name_tokens} if (_FIX_F3 and not isinstance(name_tokens, str)) else None  # FIX F3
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
                if _names_lc is None:
                    if nw == 1.0 and tok.text in name_tokens:
                        nw = ARTIST_BOOST
                else:
                    # FIX F3: compare names without regard to case. The original compared exact text, while
                    # evaluation/tuning passed lower-cased names and corpus scoring passed original-case names,
                    # so the artist boost behaved differently in the two.
                    if nw == 1.0 and tok.text.lower() in _names_lc:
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
