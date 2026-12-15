"""Compatibility entry point so that `python review_analyser.py` and `import review_analyser` keep working.

The original file was split, without modification of any function except the documented change in tune(), into:
  src/corpus_analysis/sentiment/settings.py              paths, 25 parameters, parameter-file loading
  src/corpus_analysis/sentiment/loaders.py               load_lexicon, load_subject_nouns, load_corpus
  src/corpus_analysis/sentiment/quotes.py                find_outer_quotes
  src/corpus_analysis/sentiment/custom_vader.py          CustomVADER
  src/corpus_analysis/sentiment/score_corpus.py          main()
  src/corpus_analysis/visualisation/pred_vs_gold.py      plot_pred_vs_gold()
  src/corpus_analysis/evaluation/quick_eval.py           quick_eval_main()
  src/corpus_analysis/evaluation/baseline_vader.py       baseline_vader_eval_main()
  src/corpus_analysis/calibration/monotone_calibrator.py calibration()
  src/corpus_analysis/calibration/tuning.py              tune() and the run block

As before, running this file starts the 200-trial tuning run (which overwrites data/config/globals.json)
and then quick_eval_main(). To score the corpus, run: python -m corpus_analysis.sentiment.score_corpus

The names re-exported here are copies made at import time. Code that changes analyser parameters at run time
must rebind them in corpus_analysis.sentiment.custom_vader, which is what tune() does.
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import vaderSentiment.vaderSentiment as vs  # noqa: E402,F401
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # noqa: E402,F401

from corpus_analysis.sentiment import settings as _settings, custom_vader as _custom_vader  # noqa: E402

globals().update({k: v for k, v in vars(_settings).items() if not k.startswith("__")})
globals().update({k: v for k, v in vars(_custom_vader).items() if k.startswith("_BASE_") or k in ("_BOOSTER_KEY_CACHE", "_build_booster_key_cache")})

from corpus_analysis.sentiment.loaders import load_lexicon, load_subject_nouns, load_corpus  # noqa: E402,F401
from corpus_analysis.sentiment.quotes import find_outer_quotes  # noqa: E402,F401
from corpus_analysis.sentiment.custom_vader import CustomVADER  # noqa: E402,F401
from corpus_analysis.sentiment.score_corpus import main  # noqa: E402,F401
from corpus_analysis.visualisation.pred_vs_gold import plot_pred_vs_gold  # noqa: E402,F401
from corpus_analysis.evaluation.quick_eval import quick_eval_main  # noqa: E402,F401
from corpus_analysis.evaluation.baseline_vader import baseline_vader_eval_main  # noqa: E402,F401
from corpus_analysis.calibration.monotone_calibrator import calibration  # noqa: E402,F401
from corpus_analysis.calibration.tuning import tune  # noqa: E402,F401

if __name__ == "__main__":
    runpy.run_module("corpus_analysis.calibration.tuning", run_name="__main__")
