"""
cache/sync_modifier_effects.py
──────────────────────────────
Copy any modifier_effects found in `vader_custom_lexicon.txt`
into `lexicon_cache.json`.

• Updates existing rows.
• Adds a new row if the token doesn’t exist at all.

Run from the project root:
    python cache/sync_modifier_effects.py
"""

import json
import re
import unicodedata
from pathlib import Path
from corpus_analysis import paths

TXT_PATH   = Path(paths.VADER_CUSTOM_LEXICON_TXT)
JSON_PATH  = Path(paths.LEXICON_CACHE_JSON)


# ---------- helpers -----------------------------------------------------------
def normalise(tok: str) -> str:
    """Lower‑case, strip, unify quotes/dashes, NFKC fold."""
    tok = tok.strip().lower()
    tok = tok.replace("’", "'").replace("–", "-").replace("—", "-")
    return unicodedata.normalize("NFKC", tok)


def load_modifier_map(path: Path) -> dict[str, str]:
    """Return {token→modifier_effect} for rows that HAVE a 3rd column."""
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf‑8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"\s+", line)      # tabs or spaces
        if len(parts) >= 3:
            token, _score, modifier = parts[:3]
            mapping[normalise(token)] = modifier.lower()
    print(f"found {len(mapping):,} modifier rows in {path.name}")
    return mapping
# ------------------------------------------------------------------------------


def main() -> None:
    modifiers = load_modifier_map(TXT_PATH)

    rows = json.loads(JSON_PATH.read_text(encoding="utf‑8"))
    index = {normalise(r["token"]): r for r in rows}

    patched = added = 0
    for tok_norm, mod in modifiers.items():
        if tok_norm in index:                       # ---- update existing
            row = index[tok_norm]
            if row.get("modifier_effect") != mod:
                row["modifier_effect"] = mod
                row["new_score"] = 0.0
                row["action"] = "UPDATE"
                patched += 1
        else:                                       # ---- add new
            rows.append({
                "token": tok_norm,                  # stored in lowercase
                "pos": "ADV",                       # safe default for intensifiers
                "default_score": None,
                "new_score": 0.0,
                "action": "UPDATE",
                "rationale": "added from vader_custom_lexicon.txt",
                "confidence": 0.5,
                "ambivalent": False,
                "modifier_effect": mod,
            })
            added += 1

    JSON_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf‑8")
    print(f"✔  {patched:,} rows updated")
    print(f"➕  {added:,} new rows added")


if __name__ == "__main__":
    main()
