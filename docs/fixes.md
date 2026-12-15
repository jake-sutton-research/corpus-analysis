# Corrections to the original code (F1–F21)

Requested by the repository owner after the audit ("fix any issues in code such as negators not working").
Applied only after the reorganised code had been shown to reproduce the original outputs exactly.

- Every correction is switchable. `CORPUS_ANALYSIS_LEGACY=1` turns all of them off; the code then reproduces the
  original outputs bit for bit (this is how the preservation tests run).
  `CORPUS_ANALYSIS_DISABLE_FIXES=F1,F3` turns off selected ones.
- No stored data or result was regenerated. `data/processed/ra_sentiment.csv`, `data/config/globals.json` and
  `results/original_run/` are the original files.
- Each correction is marked `FIX Fn` in the code.

## Corrections that change scores

| # | Defect in the original | Correction | Where |
|---|---|---|---|
| F1 | **Negation, intensifiers and attenuators had no effect.** The analyser inserted every modifier word, negator and raw-form word into the sentiment lexicon. VADER only looks back at preceding words that are *not* in the lexicon, so `B_INCR`, `B_DECR` and `N_SCALAR` were never applied. "This is not a brilliant record" scored as positive as "This is a brilliant record"; changing `B_INCR` or `B_DECR` by 37% changed no score in 25 test reviews. | Modifier words are kept out of the lexicon. Raw-form words that are VADER intensifiers ("very", "so") are registered under their raw form too, because the re-keyed table only held `very_adv`. During tuning, `B_INCR` (which the search ties to the negative `B_DECR`) is applied as a positive number, as the parameter loader already does. | `sentiment/custom_vader.py`, `calibration/tuning.py` |
| F2 | **Tuned title-case threshold ignored.** The parameter file and `tune()` use `QUOTE_TITLECASE_RATIO_THRESHOLD`; the analyser read `TITLECASE_RATIO_THRESHOLD`. The stored 0.3 was never used (built-in 0.6 applied), and tuning this value had no effect. | The loader reads `QUOTE_TITLECASE_RATIO_THRESHOLD` first; `tune()` also sets the name the analyser reads. | `sentiment/settings.py`, `calibration/tuning.py` |
| F3 | **Artist-name boost differed between evaluation and corpus scoring.** Names were compared by exact text; evaluation and tuning passed lower-cased names, corpus scoring passed original-case names. 259 of the 300 scored reviews received a different score depending on which path scored them. | Names are compared without regard to case. | `sentiment/custom_vader.py` |
| F4 | `C_INCR` (capitalisation emphasis) was forced negative. The stored value is 0, so there is no effect today. | Kept non-negative. | `sentiment/settings.py` |

### Measured effect on agreement with the 300 human scores

Committed parameters and calibration constants, `quick_eval`:

| Configuration | Spearman | Kendall τ-b | Pearson | RMSE | MAE | neg. recall | pos. recall |
|---|---|---|---|---|---|---|---|
| Original behaviour | 0.4001 | 0.2928 | 0.4083 | 0.3701 | 0.3020 | 0.7778 | 0.7083 |
| F1 only | 0.3895 | 0.2859 | 0.4003 | 0.3709 | 0.3013 | 0.6667 | 0.7083 |
| F2 only | 0.3986 | 0.2916 | 0.4070 | 0.3700 | 0.3022 | 0.7778 | 0.7083 |
| F3 only | 0.4013 | 0.2920 | 0.4029 | 0.3719 | 0.3039 | 0.6667 | 0.7042 |
| All corrections | 0.3955 | 0.2910 | 0.4030 | 0.3700 | 0.3013 | 0.6111 | 0.7167 |

Negative recall rests on 18 reviews with a clearly negative human score, so each review moves it by 0.056.

**Reading this.** The parameters in `data/config/globals.json` and the three calibration steps inside `score_review`
were fitted while F1–F3 were in effect as defects. Turning the defects off without refitting leaves the analyser
very slightly less aligned with the human scores. That is expected and does not show that the corrections are wrong.

**Trial re-tuning (not applied).** To see whether refitting recovers the difference, `tune()` was run in scratch
copies with identical settings in both modes (single objective, seed 1, 120 trials, 5 folds, top-5 ensemble; the
search ranges are the ones written in `tune()`, which were chosen around the original optimum):

| Mode | Spearman (CV) | Kendall (CV) | Pearson (CV) | RMSE (CV) | MAE (CV) |
|---|---|---|---|---|---|
| Original behaviour, re-tuned | 0.4625 | 0.3450 | 0.4921 | 0.2596 | 0.2072 |
| All corrections, re-tuned | 0.4518 | 0.3365 | 0.4831 | 0.2921 | 0.2355 |

On this sample and with these search ranges, working negation and intensification do not improve agreement.
The ranges for `N_SCALAR`, `B_INCR` and `B_DECR` are narrow and were set when those parameters were inert, so a
fair test needs wider ranges. Both runs also beat the committed parameters (0.40), which suggests the committed
file is not the optimum of this search. Nothing from these trial runs was written into the repository.

**What follows from switching the corrections on** (your decision; none of it has been done):
1. Re-tune (`python review_analyser.py`), ideally with wider ranges for the three modifier parameters.
2. Re-fit the three fixed calibration steps in `score_review` with the experiment scripts.
3. Re-score the corpus (`python -m corpus_analysis.sentiment.score_corpus`) and re-run Parts A–C.
Until then, results in `results/original_run/` correspond to the original behaviour, and
`CORPUS_ANALYSIS_LEGACY=1` reproduces them.

**Update, same day: full re-tuning comparison.** The re-tuning was then done properly (72 runs, scores for
reviews the tuner did not see, wide ranges included): see `retune_report.md`. Result: no demonstrable improvement in
agreement, so nothing was re-scored and the committed parameter file stays.

### Added while preparing the re-tuning comparison

| # | Defect in the original | Correction | Where |
|---|---|---|---|
| F17 | `tune()` and `quick_eval` looked up a scored review by an id without `.txt`; the lookup never matched. The tuner used no artist/title names; the evaluation took names from the file name (19 of 300 have none). | Lookup also tries the id with `.txt` | `calibration/tuning.py`, `evaluation/quick_eval.py` |
| F18 | The human-scored files have a line of dashes after the score; tuning, evaluation and baseline scored it as review text | Line removed before scoring | `sentiment/loaders.py` (`strip_gold_separator`) |

With F3, F17 and F18 on, evaluation and corpus scoring give identical scores for all 300 reviews.

### "Favourable" defined the same way in tables and figures (owner's decision, 15 Dec 2026)

| # | Difference in the original | Correction | Where |
|---|---|---|---|
| F21 | Part B: favourable = compound **>** the cut-off calculated from the human-scored sample (0.113694). Part C (steps 6, 9, 10, 20): compound **≥** the fixed 0.1137. | Part C calculates the cut-off with Part B's function and uses `>`. | `visualisation/part_c_figures.py` |

Effect on the stored scores: of 12,875 reviews in the four-group analysis, 5,111 are favourable under the calculated
cut-off against 5,110 under the fixed one; one review changes class. The committed figures in
`results/original_run/` were not regenerated.

## Corrections that do not change scores

| # | Defect | Correction | Where |
|---|---|---|---|
| F5 | Defaults table listed `LAST_SENT_PARAGRAPH_MULT` twice; a newly created parameter file lacked `LAST_PARAGRAPH_MULT` | Key corrected | `sentiment/settings.py` |
| F6 | `final_calibration.py` was a syntax error (stray indentation) | Indentation removed; function text otherwise unchanged | `experiments/calibration/final_calibration.py` |
| F7 | `stat_tester.py` default `--run C` ended in `NameError` (no Part C in that file) | Default is `A B`; `C` is no longer offered | `experiments/exploratory/stat_tester.py` |
| F8 | Labeller wrote `gendered_reviews/`, miner read `cache/gendered_reviews/` | Miner reads the labeller's folder | `paths.py` |
| F9 | Lexicon builder resumed by token text only; a word mined under two parts of speech was skipped on resume | Resumes by (token, part of speech) | `lexicon/builder.py` |
| F10 | Corpus scorer reported the corpus size as the number of rows written although 2025 reviews are skipped | Reports rows written | `sentiment/score_corpus.py` |
| F11 | Sampler printed "Wrote … to impact_stratified_sample.csv" but never wrote the file | Writes it | `corpus/regression_sampler.py` |
| F12 | Standard-VADER baseline changed if a custom analyser had been created earlier in the same process (the custom analyser edits settings inside the `vaderSentiment` package) | Baseline restores the standard settings first | `evaluation/baseline_vader.py`, `sentiment/custom_vader.py` |
| F13 | Part C step 6 failed on pandas 3 (`int()` of a one-row Series) | Takes the single value explicitly; identical on pandas 2 | `visualisation/part_c_figures.py` |
| F14 | Multi-objective tuning ignored the seed argument (`seed=None`) | Sampler receives `random_state` | `calibration/tuning.py` |
| F16 | Three Part C figures were written as `….png.png` | Single extension | `visualisation/part_c_figures.py` |

| F19 | `calibration()` used `compounds` and `gold_scores`, never defined: `NameError` | `calibration(compounds=None, gold_scores=None)` supplies them: by default the analyser's scores and the human scores for the 300 scored reviews, as `quick_eval` builds them. The committed function text is unchanged (`_calibration_as_committed`). | `calibration/monotone_calibrator.py` |
| F20 | Scraper and miner sampling could not be repeated | Optional: `CORPUS_ANALYSIS_SEED=<n>` seeds the run. Not set: unseeded, as before | `utils/seed.py` |

(F15 was considered and dropped: capping Benjamini–Hochberg values at 1 changes no current output.)

## Not corrected — needs your decision or information

| Finding | Why it was left |
|---|---|
| `sampled_regression_texts/` vs `gold_sampled_regression_texts/` | The step between them is manual (human scoring); the intended workflow is not recorded |
| Running `review_analyser.py` starts tuning rather than scoring | Kept; a separate entry point for scoring was added |
| Importing the analyser settings creates/reads the parameter file | Tuning and scoring depend on it |
| `lexicon_checker.py` only prints flags; its removal lines are commented out | Unclear whether removal was intended |
| Four lexicon rows with the text `"null"` as modifier type; token cache one entry longer than the score file | Stored data; not altered |
| All methodological notes (M1–M10 in findings.md) | Research decisions |
