"""Standard VADER, in a fresh process, before any custom analyser is created."""
import json, sys
from pathlib import Path
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from fixtures_sentences import SENTENCES, REVIEWS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
out = {"sentences": [sia.polarity_scores(s) for s in SENTENCES], "reviews": [sia.polarity_scores(r) for r in REVIEWS], "gold": {}}
for fn in sorted(Path(__import__("os").environ.get("GOLD_DIR", "gold_sampled_regression_texts")).glob("*.txt")):
    txt = fn.read_text(encoding="utf-8").strip()
    hdr, body = txt.split("\n\n", 1)
    out["gold"][fn.name] = sia.polarity_scores(body.strip())
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False, sort_keys=True)
print("standard VADER captured:", len(out["gold"]), "gold texts")
