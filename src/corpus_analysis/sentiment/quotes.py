"""Quotation scanner: find_outer_quotes(text) returns the outermost quoted spans of a text,
handling ten quote pairs, apostrophes, elisions, decades, primes/inch marks and HTML fragments.

Moved unchanged from review_analyser.py.
"""

import re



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
