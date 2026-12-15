# Migration Guide — where everything moved

Commands run from the repository root keep working under their original names: each original script name is still present in the root as a small entry point that runs the moved code.

## 1. Files

| Original file | New location | How it was moved |
|---|---|---|
| `corpus_miner.py` | `src/corpus_analysis/corpus/miner.py` | byte-identical move, then path constants → `paths.py`; statements wrapped in `main()` (structurally identical) |
| `coverage_tester.py` | `src/corpus_analysis/evaluation/coverage.py` | byte-identical move, then path constants → `paths.py` |
| `error_regression.py` | `experiments/regression/error_regression.py` | byte-identical move, then path constants → `paths.py` |
| `final_calibration.py` | `experiments/calibration/final_calibration.py` | byte-identical move; stray indentation removed (fix F6); no root entry point (the original could not run) |
| `fishers_weighting.py` | `experiments/calibration/fishers_weighting.py` | byte-identical move, then path constants → `paths.py` |
| `lexicon_builder.py` | `src/corpus_analysis/lexicon/builder.py` | byte-identical move, then path constants → `paths.py`; key read from environment |
| `lexicon_checker.py` | `src/corpus_analysis/lexicon/checker.py` | byte-identical move, then path constants → `paths.py`; statements wrapped in `main()` (structurally identical) |
| `magnitude_regression.py` | `experiments/regression/magnitude_regression.py` | byte-identical move, then path constants → `paths.py` |
| `plot_eval_sents_vs_human_scores.py` | `experiments/calibration/eval_sents_bias_families.py` | byte-identical move, then path constants → `paths.py` |
| `regression_sampler.py` | `src/corpus_analysis/corpus/regression_sampler.py` | byte-identical move, then path constants → `paths.py` |
| `restore_modifiers.py` | `src/corpus_analysis/lexicon/restore_modifiers.py` | byte-identical move, then path constants → `paths.py` |
| `review_labeller.py` | `src/corpus_analysis/annotation/gender_labeller.py` | byte-identical move, then path constants → `paths.py`; key read from environment |
| `review_scraper.py` | `src/corpus_analysis/collection/scraper.py` | byte-identical move, then path constants → `paths.py` |
| `sample_analyser.py` | `src/corpus_analysis/annotation/sample_scorer.py` | byte-identical move, then path constants → `paths.py`; key read from environment |
| `sample_lemma_counter.py` | `src/corpus_analysis/evaluation/sample_lexicon_coverage.py` | byte-identical move, then path constants → `paths.py` |
| `stat_tester.py` | `experiments/exploratory/stat_tester.py` | byte-identical move, then path constants → `paths.py` |
| `subject_noun_classifier.py` | `src/corpus_analysis/lexicon/subject_noun_classifier.py` | byte-identical move, then path constants → `paths.py`; key read from environment; statements wrapped in `main()` (structurally identical) |
| `tail_regression.py` | `experiments/regression/tail_regression.py` | byte-identical move, then path constants → `paths.py` |
| `ra_analysis_runner.py` | split into 5 modules (section 2) | functions moved as text, verified structurally identical |
| `review_analyser.py` | split into 10 modules (section 2) | functions moved as text, verified structurally identical |

## 2. Functions and classes of the two split files

### `ra_analysis_runner.py`

| Function / class | New module |
|---|---|
| `norm_id()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `describe_series()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `cohens_d()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `hedges_g()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `clean_xy()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `simplify_gender()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `ensure_outdir()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `save_table()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `wilson_ci()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `log_or_ci()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `bootstrap_ci()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `ecdf()` | `src/corpus_analysis/evaluation/stats_helpers.py` |
| `class SpearmanResult ()` | `src/corpus_analysis/evaluation/part_a_spearman.py` |
| `run_spearman()` | `src/corpus_analysis/evaluation/part_a_spearman.py` |
| `run_part_a()` | `src/corpus_analysis/evaluation/part_a_spearman.py` |
| `class ThresholdInfo ()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `load_core()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `filter_valid_groups()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `descriptive_tables()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `effect_and_tests()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `anova_and_tukey()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `temporal_trends()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `regressions()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `distribution_tests()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `compute_threshold_and_or()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `maybe_plots()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `run_part_b()` | `src/corpus_analysis/evaluation/part_b_group_analysis.py` |
| `_ensure_matplotlib()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `_fig()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `_twiny_bars()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `_rolling_ci()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `_group_year_stats()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `_greyout_mask()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `_recent_filter()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `run_part_c()` | `src/corpus_analysis/visualisation/part_c_figures.py` |
| `build_parser()` | `src/corpus_analysis/evaluation/runner.py` |
| `main()` | `src/corpus_analysis/evaluation/runner.py` |

### `review_analyser.py`

| Function / class | New module |
|---|---|
| `_load_globals()` | `src/corpus_analysis/sentiment/settings.py` |
| `load_lexicon()` | `src/corpus_analysis/sentiment/loaders.py` |
| `load_subject_nouns()` | `src/corpus_analysis/sentiment/loaders.py` |
| `load_corpus()` | `src/corpus_analysis/sentiment/loaders.py` |
| `find_outer_quotes()` | `src/corpus_analysis/sentiment/quotes.py` |
| `_build_booster_key_cache()` | `src/corpus_analysis/sentiment/custom_vader.py` |
| `class CustomVADER (apply_custom_sentiment_scores, __init__, polarity_scores, score_sentence, score_review)` | `src/corpus_analysis/sentiment/custom_vader.py` |
| `main()` | `src/corpus_analysis/sentiment/score_corpus.py` |
| `plot_pred_vs_gold()` | `src/corpus_analysis/visualisation/pred_vs_gold.py` |
| `quick_eval_main()` | `src/corpus_analysis/evaluation/quick_eval.py` |
| `baseline_vader_eval_main()` | `src/corpus_analysis/evaluation/baseline_vader.py` |
| `calibration()` | `src/corpus_analysis/calibration/monotone_calibrator.py` |
| `tune()` | `src/corpus_analysis/calibration/tuning.py` |

Module-level settings of `review_analyser.py` (the five paths, the 25 `_DEFAULT_*` values, the 25 parameters, `SPACY_MODEL`, `SPACY_DISABLES`, `BATCH_SIZE`, `N_PROCESS`, `_load_globals`) are in `src/corpus_analysis/sentiment/settings.py`. `_BASE_*`, `_BOOSTER_KEY_CACHE` and `_build_booster_key_cache` are in `sentiment/custom_vader.py`. `FAV_THRESHOLD`, `PALETTE`, `CELL_ORDER` of the runner are in `evaluation/stats_helpers.py`.

Functions inside the 18 whole-file moves keep their names and stay in their file.

## 3. Data and results

| Original | New |
|---|---|
| `reviews/` | `data/raw/reviews/` |
| `gold_sampled_regression_texts/` | `data/processed/gold_sampled_regression_texts/` |
| `cache/corpus_cache.json`, `corpus_mining.json`, `ra_sentiment.csv`, `impact_stratified_sample.csv`, `aggregate_cache.json` | `data/processed/` |
| `cache/lexicon_cache.json`, `vader_custom_lexicon.txt`, `subject_nouns.json` | `data/lexicon/` |
| `cache/globals.json`, `globals_optimised.json` | `data/config/` |
| `cache/label_cache.json`, `scrape_cache.json`, `tokens_cache.pkl`, `skipped_reviews.txt`, `soft_warnings.txt` | `data/cache/` |
| `analysis_outputs/` | `results/original_run/` (never written to) |
| default `--outdir analysis_outputs` | `results/reports` |
| `sampled_regression_texts/` (absent) | `data/processed/sampled_regression_texts/` |
| `gendered_reviews/` (absent) | `data/processed/gendered_reviews/` |

All 20,414 original data and result files are byte-identical at the new location (`tests/test_preservation_cli_and_scripts.py::test_data_files_are_byte_identical_to_the_original_repository`).

## 4. Necessary changes made during the move (each verified)

| # | Change | Verification |
|---|---|---|
| U1 | File locations defined once in `src/corpus_analysis/paths.py`; 58 path literals replaced | checksums; every output identical |
| U2 | OpenAI key read from `OPENAI_API_KEY` / `.env` | offline replay: identical requests, prints and files |
| U3 | `tune()` reaches the analyser's parameters through `vars(custom_vader)` instead of its own module namespace (5 call sites) | fixed-seed tuning run and per-parameter sensitivity identical |
| U4 | `corpus_miner.py`, `lexicon_checker.py`, `subject_noun_classifier.py`: statements wrapped in `main()` | statements structurally identical; seeded miner output byte-identical |
| U5 | `score_corpus.py`, `quick_eval.py`, `baseline_vader.py` gained an `if __name__ == "__main__"` entry | additive only |
| U6 | Comment banners between functions in the two split files were not carried over; comments inside functions are intact | — |

## 5. Putting this on a branch of your repository

The restructuring was prepared outside your repository (commits and branches could not be created there from the working environment). To record it as a branch:

```bash
git clone https://github.com/jake-sutton-research/corpus-analysis && cd corpus-analysis
git checkout -b restructure/non-destructive
git rm -r -q .                      # remove tracked files from the branch only; main is untouched
unzip -q /path/to/corpus-analysis-restructured.zip -d ..   # the archive's top folder is corpus-analysis/
git add -A && git commit -m "Non-destructive restructuring"
```

Git records the data files as renames because their content is identical.
