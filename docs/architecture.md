# Architecture

## Principles

- **Files are the interfaces.** As in the original, steps communicate through files in `data/`; no step imports another
  step's results in memory. `src/corpus_analysis/paths.py` is the single list of those files.
- **Functions were moved, not rewritten.** The two large files were split by cutting them at function boundaries.
  A structural comparison confirms 49 of 50 functions and classes are identical to the original; the fiftieth
  (`tune`) differs in five places, described below.
- **Original names keep working.** Every original script name exists in the repository root and runs the moved code.
- **Two behaviours.** `config.py` switches between the corrected code (default) and the original behaviour.

## Layers

```text
            paths.py   config.py   utils/env.py
                 │          │           │
collection ─► annotation ─► corpus ─► lexicon ─► sentiment ─► calibration
                                                    │              │
                                                    └──► evaluation ◄──┘ ──► visualisation
experiments/ (stand-alone scripts; read data/processed/ra_sentiment.csv and the human-scored sample)
```

## Modules

| Module | Responsibility | Status |
|---|---|---|
| `collection/scraper.py` | download and parse RA review pages | main |
| `annotation/gender_labeller.py` | GPT-4o labels: author gender, artist name, artist gender | main |
| `annotation/sample_scorer.py` | GPT-4 0–10 scores for sampled reviews | alternative (human scores were used) |
| `corpus/miner.py` | corpus cache, group balancing, part-of-speech mining | main |
| `corpus/regression_sampler.py` | stratified, weighted sample for human scoring | main |
| `lexicon/builder.py` | GPT-4o lexicon scores | main |
| `lexicon/checker.py`, `restore_modifiers.py` | lexicon maintenance | main |
| `lexicon/subject_noun_classifier.py` | subject-noun weights | main |
| `sentiment/settings.py` | paths, 25 parameters, parameter file | main |
| `sentiment/loaders.py` | lexicon, subject nouns, corpus | main |
| `sentiment/quotes.py` | quotation scanner | main |
| `sentiment/custom_vader.py` | the analyser and its fixed calibration chain | main |
| `sentiment/score_corpus.py` | score all reviews | main |
| `calibration/tuning.py` | Optuna tuning | main |
| `calibration/monotone_calibrator.py` | isotonic / PCHIP calibrator | alternative; not runnable as committed |
| `evaluation/quick_eval.py` | agreement with human scores | main |
| `evaluation/baseline_vader.py` | standard VADER on the same sample | baseline |
| `evaluation/coverage.py`, `sample_lexicon_coverage.py` | coverage reports | main |
| `evaluation/stats_helpers.py`, `part_a_spearman.py`, `part_b_group_analysis.py`, `runner.py` | group statistics | main |
| `visualisation/part_c_figures.py`, `pred_vs_gold.py` | figures | main |
| `experiments/calibration/fishers_weighting.py` | Fisher weighting search | experimental; source of constants in use |
| `experiments/regression/magnitude_regression.py` | magnitude correction search | experimental; source of constants in use |
| `experiments/regression/error_regression.py`, `tail_regression.py` | alternative corrections | alternative |
| `experiments/calibration/eval_sents_bias_families.py` | bias-family comparison | alternative |
| `experiments/calibration/final_calibration.py` | seven-segment calibration | alternative; not called |
| `experiments/exploratory/stat_tester.py` | earlier Parts A and B | historical |

Labels follow evidence in the code: "main" produces or consumes files that later steps depend on; "source of
constants in use" means the fixed steps in `score_review` have the same functional form with values inside that
script's default search ranges; "alternative" forms are not used by `score_review`; "historical" duplicates a
main implementation with older labels. `src/corpus_analysis/regression/` is an empty package reserved for shared
regression helpers; the regression experiments were left self-contained (see `stage_reports.md`).

## How analyser parameters flow

1. `sentiment/settings.py` reads `data/config/globals.json` at import and defines the 25 parameters.
2. `sentiment/custom_vader.py` imports those names; `CustomVADER` reads them as module-level names each time it scores.
3. `calibration/tuning.tune()` tries parameter values by rebinding those names **in `custom_vader`'s namespace**
   (`vars(_custom_vader)`), scores, and restores them; at the end it writes the best values to the parameter file.
   In the original single file this was done with `globals()`. This is the only code change the split required.
4. The names re-exported by the root `review_analyser.py` are copies; changing them has no effect on scoring.

## Global state to be aware of

- `CustomVADER` replaces the negation list, the booster table and four increments inside the `vaderSentiment`
  package. All analysers in one process share them.
- `evaluation/stats_helpers.py` silences `FutureWarning` and enables pandas copy-on-write when imported.
- Importing `sentiment/settings.py` creates `data/config/globals.json` if it does not exist.

## Dependencies and configuration

`pyproject.toml` pins the versions used to capture the reference outputs. Configuration lives in three places:
file locations in `paths.py`; analyser parameters in `data/config/globals.json` with defaults in
`sentiment/settings.py`; behaviour switches in `config.py` (environment variables). Experiment options are
command-line arguments of each experiment script (`--help`). The OpenAI key comes from the environment or `.env`.
