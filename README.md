# Corpus Analysis of Resident Advisor Reviews

Computational-linguistics research code for measuring how favourably Resident Advisor (RA) electronic-music reviews
(2002–2024) describe their subject, and for comparing that favourability across author gender and artist gender
(FLINTA / cisgender men), over time.

The project builds a domain-specific sentiment lexicon, scores every review with a customised VADER analyser,
calibrates the scores against 300 human-scored reviews, and runs group statistics on the result.

This repository is a **non-destructive reorganisation** of the original 20-script project. Every script, experiment,
data file and committed result of the original is still here; `docs/migration_guide.md` says where each one went.
Statements about behaviour in this README describe what the code does and what was measured when it was run;
they are not claims about the research findings.

## Contents

- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Running](#running)
- [The sentiment analyser](#the-sentiment-analyser)
- [Lexicon construction](#lexicon-construction)
- [Corpus analysis](#corpus-analysis)
- [Calibration and regression experiments](#calibration-and-regression-experiments)
- [Statistical evaluation](#statistical-evaluation)
- [Corrected and original behaviour](#corrected-and-original-behaviour)
- [Tests](#tests)
- [Known limitations](#known-limitations)

## Pipeline

```text
1 collection   review_scraper.py            RA pages            -> data/raw/reviews/*.txt
2 annotation   review_labeller.py (GPT-4o)  reviews             -> data/cache/label_cache.json, data/processed/gendered_reviews/
3 corpus       corpus_miner.py              labels + reviews    -> data/processed/corpus_cache.json, corpus_mining.json
4 lexicon      lexicon_builder.py (GPT-4o)  mined lemmas        -> data/lexicon/lexicon_cache.json, vader_custom_lexicon.txt
               lexicon_checker.py, restore_modifiers.py
               subject_noun_classifier.py (GPT-4o)              -> data/lexicon/subject_nouns.json
               coverage_tester.py                               (coverage report)
5 sentiment    corpus_analysis.sentiment.score_corpus           -> data/processed/ra_sentiment.csv
6 sampling     regression_sampler.py                            -> data/processed/sampled_regression_texts/ (300 reviews)
               human scoring (0-10)                             -> data/processed/gold_sampled_regression_texts/
7 calibration  review_analyser.py (tune), experiments/*         -> data/config/globals.json, constants in score_review()
8 evaluation   quick_eval, baseline_vader, ra_analysis_runner.py -> results/reports/
```

Steps 1, 2 and 4 contact external services and are not repeatable exactly (web pages change; the language model
answers vary). Their outputs as used in the study are stored in `data/`.

## Repository layout

```text
src/corpus_analysis/
  paths.py            every file location, with its original location
  config.py           switches between corrected and original behaviour
  collection/         scraper
  annotation/         gender_labeller, sample_scorer
  corpus/             miner, regression_sampler
  lexicon/            builder, checker, restore_modifiers, subject_noun_classifier
  sentiment/          settings, loaders, quotes, custom_vader, score_corpus
  calibration/        tuning (Optuna), monotone_calibrator
  evaluation/         quick_eval, baseline_vader, coverage, sample_lexicon_coverage,
                      stats_helpers, part_a_spearman, part_b_group_analysis, runner
  visualisation/      pred_vs_gold, part_c_figures
  utils/              env (credential loading)
experiments/
  calibration/        fishers_weighting, eval_sents_bias_families, final_calibration
  regression/         magnitude_regression, tail_regression, error_regression
  exploratory/        stat_tester (historical version of Parts A and B)
data/                 raw/, processed/, lexicon/, config/, cache/, samples/
results/
  original_run/       the outputs committed with the original project; never written to
  reports/            default output folder of new runs
tests/                preservation tests, tests of the corrections, reference outputs from the original code
docs/                 inventory, feature checklist, findings, fixes, architecture, migration guide, stage reports
*.py (root)           entry points with the ORIGINAL script names; each runs the moved code
```

## Installation

Python 3.11 or newer. The versions in `pyproject.toml` are the ones under which the reference outputs were captured
and under which the committed Part B tables were reproduced to 12 decimal places.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m spacy download en_core_web_sm          # model version 3.8.0 was used
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('vader_lexicon')"
cp .env.example .env                             # only needed for the four OpenAI-backed scripts
```

pandas must stay on 2.x: with pandas 3 one step of Part C failed in the original code (corrected here, see F13,
but untested on pandas 3 beyond that step).

`OPENAI_API_KEY` is read from the environment or from `.env`. No key is stored in the code.

## Running

Run everything from the repository root; file locations are relative to it.

| Task | Command |
|---|---|
| Score the corpus (overwrites `data/processed/ra_sentiment.csv`) | `python -m corpus_analysis.sentiment.score_corpus` |
| Evaluate against the 300 human scores | `python -m corpus_analysis.evaluation.quick_eval` |
| Standard-VADER baseline | `python -m corpus_analysis.evaluation.baseline_vader` |
| Tune parameters (200 trials; overwrites `data/config/globals.json`), then evaluate | `python review_analyser.py` |
| Group statistics and figures | `python ra_analysis_runner.py --run A B C --plots` |
| Calibration / regression experiments | `python fishers_weighting.py --help`, `magnitude_regression.py`, `error_regression.py`, `tail_regression.py`, `plot_eval_sents_vs_human_scores.py` |
| Coverage reports | `python coverage_tester.py`, `python sample_lemma_counter.py` |
| Earlier data steps | `python review_scraper.py`, `review_labeller.py`, `corpus_miner.py`, `lexicon_builder.py`, `lexicon_checker.py`, `restore_modifiers.py`, `subject_noun_classifier.py`, `regression_sampler.py`, `sample_analyser.py` |

Scripts that write into `data/` overwrite the stored outputs of the study. Work on a copy if you want to keep them.

## The sentiment analyser

`corpus_analysis.sentiment.custom_vader.CustomVADER` extends `vaderSentiment.SentimentIntensityAnalyzer`.

1. **Tokens.** Each review is parsed with spaCy (`en_core_web_sm`). Tokens are looked up as `lemma_pos`
   (for example `brilliant_adj`), so the same word can carry different scores as different parts of speech.
   A fixed set of function words and all negators are kept in raw form for VADER's idiom rules.
2. **Lexicon.** Scores come from `data/lexicon/lexicon_cache.json` (14,762 rows), clipped to ±4, then scaled by
   `POS_TOKEN_SCALAR` / `NEG_TOKEN_SCALAR` and shifted by `POS_TOKEN_ADJ` / `NEG_TOKEN_ADJ`.
3. **Modifiers.** VADER's intensifier list is re-keyed to `lemma_pos`; lexicon rows marked `intensifier`,
   `attenuator` or `negator` extend it. Increments are `B_INCR`, `B_DECR`; negation multiplies by `N_SCALAR`.
4. **Quotations.** `sentiment.quotes.find_outer_quotes` finds quoted spans (ten quote styles, with guards for
   apostrophes, elisions, decades, inch marks and HTML). Each quote is typed as title, single word, short phrase
   or passage. Title quotes are left out of scoring and boost the sentence; the other types are down-weighted.
5. **Sentence score.** Positive, negative and neutral proportions come from VADER; the compound is
   `tanh(COMPOUND_ALPHA · (ln((pos + 1e-6) / (NEGATIVE_WEIGHT·neg + NEUTRAL_WEIGHT·neu + 1e-6)) + BIAS))`.
6. **Sentence weight.** Token count × artist/title name-mention boost × subject-noun boost (nouns in subject,
   attribute, object or root position, weighted by `data/lexicon/subject_nouns.json`) × title-quote boost
   × position in the paragraph (first / last sentence).
7. **Aggregation.** Weighted mean per paragraph, then across paragraphs weighted by position in the review
   (first / last non-neutral paragraph). `eval_sents` counts the sentences that carried sentiment.
8. **Calibration chain** (fixed constants inside `score_review`): Fisher-z weighting by `eval_sents`
   (k = 0.30, m = 13.5, a = 2.425), magnitude correction (p = 0.66, a = 0.66, β = 0), then a three-segment cubic
   scale calibration.

The 25 tunable parameters, their built-in defaults and the tuned values in `data/config/globals.json` are listed in
`docs/inventory.md`, section 6.

## Lexicon construction

`corpus_miner.py` collects every adjective, adverb, noun, verb and subject noun that appears in reviews of both
artist groups, with example sentences. `lexicon_builder.py` sends each lemma with ten examples and its default VADER
score to GPT-4o (temperature 0.4), which returns a new score, an action, a rationale, a confidence, an ambivalence
flag and a modifier type. `lexicon_checker.py` prints flags for suspect rows; `restore_modifiers.py` copies modifier
labels between the two lexicon files; `subject_noun_classifier.py` assigns each subject noun one of four weights.
No agreement check of these model-produced labels against human judgement is present in the repository.

## Corpus analysis

Cleaning (HTML removal, NLTK sentence splitting, sentences must end in `.`, `!` or `?`), year × group balancing by
random down-sampling, spaCy lemmatisation and part-of-speech tagging, subject-noun detection by dependency label,
lexical frequency counts by review, and coverage reports. `regression_sampler.py` selects reviews for human scoring
by group × period × sentiment band with weights for token influence, uncertainty and rare tokens.

## Calibration and regression experiments

All are kept; labels follow the evidence in the code (`docs/architecture.md`).

| Script | Status | What it explores |
|---|---|---|
| `calibration/tuning.py` (`tune`) | main | Optuna search over the analyser parameters, multi- or single-objective |
| `experiments/calibration/fishers_weighting.py` | experimental, source of constants in use | Fisher-z weighting by `eval_sents` |
| `experiments/regression/magnitude_regression.py` | experimental, source of constants in use | signed power, z-gain, convex blend |
| `experiments/regression/error_regression.py` | alternative | ten warp families with affine fit |
| `experiments/regression/tail_regression.py` | alternative | joint centre boost + asymmetric tail with symmetry penalty |
| `experiments/calibration/eval_sents_bias_families.py` | alternative | Fisher weighting against five bias families |
| `experiments/calibration/final_calibration.py` | alternative, not called | seven-segment piecewise calibration |
| `calibration/monotone_calibrator.py` (`calibration`) | alternative, not runnable as committed | isotonic / PCHIP calibrator |
| `evaluation/baseline_vader.py` | baseline | unmodified VADER |

## Statistical evaluation

`ra_analysis_runner.py`:

- **Part A** — Spearman correlation between human scores and model scores on the 300 reviews.
- **Part B** — four cells (author gender → artist gender): descriptives; Welch t-test, Mann–Whitney U, Cohen's d,
  Hedges' g with Benjamini–Hochberg adjustment; two-way ANOVA and Tukey HSD; yearly trends; OLS with HC3 errors;
  Kolmogorov–Smirnov and Levene tests; favourability threshold, proportions and odds ratios.
- **Part C** — 20 figure steps (rolling means, distributions, gap over time with bootstrap intervals, favourable
  share and log odds ratios, heat map, ridge and ECDF plots, within-author paired differences with Wilcoxon,
  mixed-effects model, marginal effects, quantile trends, extremes, sample composition, partial residuals,
  adjusted shares from a binomial GLM).

Measured when the code was run during the restructuring (original behaviour, committed parameters, the same 300
reviews that were used for tuning and calibration, so these are in-sample figures):

| | Spearman | Kendall τ-b | Pearson | RMSE | MAE |
|---|---|---|---|---|---|
| Custom analyser (`quick_eval`) | 0.400 | 0.293 | 0.408 | 0.370 | 0.302 |
| Standard VADER (`baseline_vader`) | 0.241 | 0.169 | 0.102 | 0.705 | 0.630 |

## Corrected and original behaviour

The audit found defects in the original code (`docs/findings.md`). They were first preserved exactly and verified,
then corrected (`docs/fixes.md`, F1–F21). The corrected behaviour is the default. The original is one switch away:

```bash
CORPUS_ANALYSIS_LEGACY=1 python -m corpus_analysis.evaluation.quick_eval        # original behaviour, bit for bit
CORPUS_ANALYSIS_DISABLE_FIXES=F1,F3 python -m corpus_analysis.evaluation.quick_eval   # selected corrections off
```

**Important.** The stored score file `data/processed/ra_sentiment.csv`, the tuned parameters and the calibration
constants were all produced with the original behaviour, and they have been kept. The corrections that change scores
are F1 (negation and intensifiers), F2 (title-case threshold), F3, F17 and F18 (name matching and the separator line
in the human-scored files). With the committed parameters the corrected analyser agrees with the human scores
slightly less well than the original (Spearman 0.392 against 0.400).

A full re-tuning with the corrections on was compared against the 300 human scores on 15 December 2026
(`docs/retune_report.md`). Agreement on reviews the tuner had not seen was not demonstrably better than the
original (Kendall +0.008, 95% interval −0.034 to +0.047), so the corpus was **not** re-scored and no parameters
were replaced.

Optional: `CORPUS_ANALYSIS_SEED=<integer>` makes the scraper's and miner's random sampling repeatable (F20).

## Tests

```bash
pytest -m "not slow"     # about 4 minutes
pytest                   # adds the five experiment runs, corpus mining and coverage: about 25 minutes
```

The preservation tests run the code with `CORPUS_ANALYSIS_LEGACY=1` and compare with `tests/baselines/original/`,
which was captured from the original, unmodified scripts. Numbers must match within 1e-12 and text exactly.
`tests/test_fixes.py` checks the corrected behaviour. Do not regenerate the baselines from this code.

## Known limitations

See `docs/findings.md` for the full list. In short: parameters, calibration and the favourability threshold are
fitted on the same 300 reviews used to report agreement; labels and lexicon come from a language model without a
recorded validation; several steps are not reproducible exactly (unseeded sampling, model temperature); the stored
score file predates the last calibration step of the current code.
