"""Count how many of the 300 human-scored reviews tune() scores WITH artist/title name tokens (one trial)."""
import sys
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
from corpus_analysis.calibration import tuning
from corpus_analysis.sentiment.custom_vader import CustomVADER
seen = {}
_orig = CustomVADER.score_review
def _spy(self, doc, name_tokens=""):
    seen[doc.text] = bool(name_tokens)
    return _orig(self, doc, name_tokens)
CustomVADER.score_review = _spy
tuning.tune(random_state=1, n_trials=1, multi_objective=False, ensemble_top_k=1)
print(f"WITH_NAMES={sum(seen.values())} OF={len(seen)}")
