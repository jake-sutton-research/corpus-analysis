"""Build the custom sentiment lexicon with GPT-4o (was: lexicon_builder.py).

Each mined lemma is sent with ten example sentences and its default VADER score; the reply gives a new score, an
action, a rationale, a confidence, an ambivalence flag and a modifier type. Resumable; saves every ten items.
Writes data/lexicon/lexicon_cache.json and data/lexicon/vader_custom_lexicon.txt. Needs OPENAI_API_KEY.
Run: python lexicon_builder.py
"""
import os
import re
import time
import json
from typing import Any, Dict, List

import openai
from openai import OpenAI
from corpus_analysis import paths
from corpus_analysis.config import fix_enabled

# ───────────────────────  PATHS & CONSTANTS  ─────────────────────── #
INPUT_JSON = paths.CORPUS_MINING_JSON
OUTPUT_JSON = paths.LEXICON_CACHE_JSON
OUTPUT_LEXICON = paths.VADER_CUSTOM_LEXICON_TXT
MODEL_NAME = "gpt-4o"
TEMPERATURE = 0.4
MAX_RETRIES = 3
from corpus_analysis.utils.env import get_openai_api_key
OPENAI_API_KEY = get_openai_api_key()  # read from the environment / .env; never stored in code
client = OpenAI(api_key=OPENAI_API_KEY)

# ─────────────────────  SYSTEM PROMPT  ─────────────────────── #
SYSTEM_PROMPT = """You are refining VADER’s lexicon to gauge how positively Resident Advisor (RA) electronic music reviews (2002–2024) evaluate an artist or release.

Critically evaluate the lemma provided by the user and determine the most appropriate new_score and modifier_effect based on its role in this context.

1. Descriptive or Neutral Lemmas (null or 0.0)
Lemmas that do not express clear approval or critique of an artist, release, or performance, including those related to genre, production, time, identity, or mood.
• Includes: dub, minimal, lo‑fi, synth, dark, bright, tense, British, solo, final
• Even if emotionally charged elsewhere (e.g. sad, bright), they are neutral in RA unless used evaluatively.
• Also includes vague or general-purpose lemmas and non-modifying function lemmas (e.g. own, the), unless they clearly act as evaluators, modifiers, or negators.
→ KEEP or UPDATE with new_score = null to fully exclude the lemma from sentiment analysis; if needed for parsing but with no sentiment, UPDATE with new_score = 0.0 instead.
→ If the lemma expresses musical mood in a vivid or complex way, see Section 3 instead.

2. Evaluative Lemmas (±0.5 to ±2.5)
Lemmas that signal clear approval or critique of an artist, release, or performance — including evaluative adjectives, nouns, verbs, and adverbs.
Soft praise (+0.5 to +1.5): pleasant, supports, emotional, deep, subtle, smooth, fresh, gracefully, vibrant, catchy, delivers, gently, satisfying
Strong praise (+1.5 to +2.5): excellent, remarkable, brilliant, gorgeous, flawlessly, shines, irresistible, masterpiece
Soft critique (–0.5 to –1.5): underwhelms, awkwardly, tame, generic, pleasant (used faintly), flimsy, meanders, clumsily, flop
Strong critique (–1.5 to –2.5): disappointing, boring, bad, fails, mess, unlistenable, painfully
→ Always UPDATE with a well-judged new_score in this range.

3. Vivid & Complex Musical Mood Lemmas (+0.5 to +1.5)
Lemmas that describe the music’s emotional or atmospheric mood.
• Mostly descriptive (e.g. light, dark) → see Section 1.
• Vivid or complex (e.g. ominous, ethereal, melancholic, poignant, visceral) → UPDATE with new_score = +0.5 to +1.5
• new_score must not be negative — even for dark emotions — as these lemmas signal soft praise for the music’s expressive impact in electronic music writing.
• new_score depends on how expressive and rare the lemma is within electronic music writing — assess thoughtfully.

4. Sentiment-Modifying Lemmas (Intensifiers, Attenuators, Negators)
Lemmas that primarily shift or invert the sentiment of nearby evaluative words, rather than carrying sentiment themselves.
• Intensifiers: incredibly, highly, totally, deeply → modifier_effect = "intensifier"
• Attenuators (hedging words): somewhat, slightly, mildly, relatively, barely, hardly → modifier_effect = "attenuator"
• Negators: not, never, without → modifier_effect = "negator"
→ Always UPDATE with new_score = 0.0 and assign the correct modifier_effect.

–––

Respond **only** and **exactly** in the following format — one valid JSON line, no explanation, no commentary:
{"action":"KEEP"|"UPDATE","new_score":float|null,"rationale":"…","confidence":0–1,"ambivalent":true|false,"modifier_effect":"intensifier"|"attenuator"|"negator"|null}

Field explanations:
• action: "KEEP" only if modifier_effect is null AND the default score of null is appropriate; otherwise "UPDATE".
• new_score: A number from –2.5 to +2.5. Use null to exclude the lemma entirely, or 0.0 if it should be retained but not contribute sentiment.
• rationale: A clear one-line explanation (under 25 words).
• confidence: From 0 (low confidence) to 1 (high confidence).
• ambivalent: true only if the lemma has both positive and negative connotations in RA reviews.
• modifier_effect: Only used for lemmas in Section 4; null for all others.
"""

# ─────────────────────  POS CATEGORY MAP  ─────────────────────── #
POS_MAP = {
    "adjectives": "ADJ",
    "adverbs": "ADV",
    "nouns": "NOUN",
    "verbs": "VERB",
    "subject_nouns": "NOUN",
}

def flatten(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten the nested JSON structure into a list of token entries with POS, score, and examples."""
    flat_data: List[Dict[str, Any]] = []
    for category, items in data.items():
        pos_tag = POS_MAP.get(category, "X")  # Default to 'X' if unrecognized
        if pos_tag == "X":
            continue
        for word, _freq, score, ex in items:
            # Combine and trim examples to 10
            examples = (ex.get("FLINTA", []) + ex.get("Cis-Male", []))[:10]
            examples += [""] * (10 - len(examples))  # Pad with empty strings
            flat_data.append({
                "token": word,
                "pos": pos_tag,
                "default_score": score,
                "examples": examples,
            })
    return flat_data

def gpt_call(messages: List[Dict[str, str]]) -> str:
    """Make a GPT call with structured prompt messages."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            messages=messages,
        )
        return response.choices[0].message.content.strip()
    except openai.OpenAIError as e:
        raise RuntimeError(f"OpenAI error: {e}")

def main() -> None:
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        entries = flatten(json.load(f))

    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            json_rows = json.load(f)
        completed_tokens = {row["token"] for row in json_rows}
        if fix_enabled("F9"):
            # FIX F9: resume by (token, part of speech); by token alone, a word mined under two parts of speech
            # was skipped the second time on a resumed run.
            completed_tokens = {(row["token"], row["pos"]) for row in json_rows}
        print(f"Resuming from previous output — {len(json_rows)} tokens already processed.")
    else:
        json_rows = []
        completed_tokens = set()

    for i, entry in enumerate(entries, 1):
        if ((entry["token"], entry["pos"]) if fix_enabled("F9") else entry["token"]) in completed_tokens:
            continue
        default_score_text = "null" if entry["default_score"] is None else str(entry["default_score"])
        example_lines = "\n".join(f"{idx + 1}. {example}" for idx, example in enumerate(entry["examples"]))

        user_prompt = (
            f"Lemma: {entry['token']}\n"
            f"POS: {entry['pos']}\n"
            f"Default VADER score: {default_score_text}\n"
            f"Examples:\n{example_lines}"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]


        retries = 0
        while retries < MAX_RETRIES:
            try:
                raw = gpt_call(messages)
                parsed = json.loads(raw)
                break
            except Exception as err:
                retries += 1
                wait_time = 2 ** retries
                print(f"[RETRY {retries}] {entry['token']}: {err} — retrying in {wait_time}s")
                time.sleep(wait_time)
        else:
            print(f"[FAIL] {entry['token']}: reached max retries")
            continue

        row = {
            "token": entry["token"],
            "pos": entry["pos"],
            "default_score": entry["default_score"],
            "new_score": parsed.get("new_score"),
            "action": parsed.get("action"),
            "rationale": parsed.get("rationale"),
            "confidence": parsed.get("confidence"),
            "ambivalent": parsed.get("ambivalent"),
            "modifier_effect": parsed.get("modifier_effect"),
        }

        json_rows.append(row)
        print(f"[{i}/{len(entries)}] {entry['token']:<18} → {row['action']} {row['new_score']} ({row['modifier_effect']})")

        # Save progress every 10 iterations
        if i % 10 == 0:
            with open(OUTPUT_JSON, "w", encoding="utf-8") as jf:
                json.dump(json_rows, jf, indent=2, ensure_ascii=False)

    # Save full JSON with annotation data
    with open(OUTPUT_JSON, "w", encoding="utf-8") as jf:
        json.dump(json_rows, jf, indent=2, ensure_ascii=False)

    # Save lexicon file in VADER format
    updated_lexicon = {
        row["token"]: float(row["new_score"])
        for row in json_rows
        if row["action"] == "UPDATE" and isinstance(row["new_score"], (int, float))
    }

    with open(OUTPUT_LEXICON, "w", encoding="utf-8") as f:
        for row in sorted(json_rows, key=lambda x: x["token"]):
            if row["action"] == "UPDATE" and isinstance(row["new_score"], (int, float)):
                token = row["token"]
                score = float(row["new_score"])
                modifier = row.get("modifier_effect")
                if modifier:
                    f.write(f"{token}\t{score:.3f}\t{modifier}\n")
                else:
                    f.write(f"{token}\t{score:.3f}\n")

    print(f"Custom VADER lexicon written to {OUTPUT_LEXICON} with {len(updated_lexicon)} entries.")

if __name__ == "__main__":
    main()
