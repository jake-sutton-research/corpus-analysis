# Corpus Analysis — Repository Audit and Inventory

Repository: `jake-sutton-research/corpus-analysis` (branch `main`, 2 commits, head `fe9954de`)
Audit date: 15 December 2026. This inventory describes the ORIGINAL repository at commit `fe9954de`, before restructuring; paths and line numbers are the original ones. See migration_guide.md for new locations.

**How this audit was done.** The repository was cloned read-only. Every Python file was parsed to list every function, class, constant, import and command-line option (Appendix A is generated directly from the code). The scoring core, statistics, sampling, lexicon and labelling code were then read line by line. The long search loops inside the four regression scripts and inside `tune()` / `calibration()` were read at outline level (signatures, options, inputs, outputs, seeds); they will be read in full when their baselines are captured in Stage 0 of the plan. **No code has been executed yet**, so every behavioural statement here comes from reading and is marked for confirmation by running.

## 1. Size and shape

| Item | Count |
|---|---|
| Python scripts | 20 (9,122 lines), all in the repository root, no packages |
| Largest files | `review_analyser.py` (2,392 lines), `ra_analysis_runner.py` (1,402), `error_regression.py` (832), `plot_eval_sents_vs_human_scores.py` (755) |
| Raw review files (`reviews/`) | 20,053 text files |
| Scored sample (`gold_sampled_regression_texts/`) | 300 text files, each headed `Score: x.y` (0–10 scale) |
| Cache files (`cache/`) | 15 files, about 180 MB |
| Committed results (`analysis_outputs/`) | 46 files (tables as CSV + Markdown, 19 figures, 2 loose PNGs) |
| Total checkout | about 341 MB |
| Packaging, dependency list, README, tests, licence | none present |

No script imports another script. The project is coupled only through files on disk, using paths relative to the folder the script is run from.

## 2. How the project operates today (pipeline as found in the code)

```text
review_scraper.py ──► reviews/*.txt  (+ cache/scrape_cache.json, skipped_reviews.txt, soft_warnings.txt)
        │
review_labeller.py (GPT-4o) ──► cache/label_cache.json  + gendered_reviews/*.txt
        │
corpus_miner.py ──► cache/corpus_cache.json   (cleaned text + labels)
        │        └─► cache/corpus_mining.json  (lemmas by part of speech + example sentences)
        │
        ├─ lexicon_builder.py (GPT-4o) ──► cache/lexicon_cache.json + cache/vader_custom_lexicon.txt
        │      lexicon_checker.py  (flags suspect entries, rewrites the same file)
        │      restore_modifiers.py (copies modifier labels from the .txt back into the .json)
        ├─ subject_noun_classifier.py (GPT-4o) ──► cache/subject_nouns.json
        └─ coverage_tester.py  (prints coverage tables, shows 2 histograms)
        │
review_analyser.py : main()  ──► cache/ra_sentiment.csv   (custom VADER score per review)
        │
regression_sampler.py ──► cache/impact_stratified_sample.csv + sampled_regression_texts/*.txt
        │                 (+ cache/tokens_cache.pkl)
sample_analyser.py (GPT-4) ──► writes "Score:" headers into sampled_regression_texts/*.txt
sample_lemma_counter.py     ──► prints lexicon coverage on the sample
        │
        │   gold_sampled_regression_texts/  (300 scored reviews; how they were scored is not recorded in the code)
        │
review_analyser.py : tune() / quick_eval_main() / baseline_vader_eval_main() / calibration()
fishers_weighting.py, magnitude_regression.py, error_regression.py, tail_regression.py,
plot_eval_sents_vs_human_scores.py, final_calibration.py      (calibration experiments)
        │
ra_analysis_runner.py (Parts A, B, C)  ──► analysis_outputs/
stat_tester.py (earlier version of Parts A and B)
```

## 3. Script inventory

| Script | Lines | What it does | How it runs | Reads | Writes |
|---|---|---|---|---|---|
| `review_scraper.py` | 211 | Samples review IDs per year (2,000 per year from fixed ID ranges), downloads RA review pages, extracts title/date/author/keywords/body | `main()` | ra.co, `cache/scrape_cache.json` | `reviews/*.txt`, scrape cache, two log files |
| `review_labeller.py` | 185 | Asks GPT-4o for author gender, artist name, artist gender per review | `main()` (cache loaded at import) | `reviews/`, `cache/label_cache.json` | `cache/label_cache.json`, `gendered_reviews/*.txt` |
| `corpus_miner.py` | 235 | Builds cleaned corpus; balances FLINTA and cis-male artist groups per year by random down-sampling; mines adjectives, adverbs, nouns, verbs, subject nouns with example sentences and default VADER scores | whole file runs on import (no `main`) | `cache/label_cache.json`, `cache/gendered_reviews/`, `cache/corpus_cache.json` | `cache/corpus_cache.json`, `cache/corpus_mining.json` |
| `coverage_tester.py` | 170 | Lexicon/mining coverage of the corpus by part of speech, per-review thresholds (1, 5, 10, 20), shared lemmas across groups, 2 histograms | `main()` | corpus cache, lexicon cache or mining JSON | screen only |
| `lexicon_builder.py` | 201 | Sends each mined lemma with 10 example sentences to GPT-4o to get a new sentiment score, action, rationale, confidence, ambivalence flag, modifier type; resumable | `main()` | `cache/corpus_mining.json` | `cache/lexicon_cache.json`, `cache/vader_custom_lexicon.txt` |
| `lexicon_checker.py` | 36 | Prints flags for malformed, low-confidence, null-scored-modifier, negative-emotion-word and non-zero-modifier entries; rewrites the file | whole file runs on import | `cache/lexicon_cache.json` | same file |
| `restore_modifiers.py` | 82 | Copies modifier labels from the text lexicon into the JSON lexicon, adding missing rows | `main()` | both lexicon files | `cache/lexicon_cache.json` |
| `subject_noun_classifier.py` | 80 | Asks GPT-4o to place each subject noun in one of four weight classes (2.0, 1.5, 1.2, 1.0) | whole file runs on import | `cache/corpus_mining.json` | `cache/subject_nouns.json` |
| `review_analyser.py` | 2,392 | The custom VADER analyser, quotation scanner, corpus scoring, evaluation against scored sample, baseline VADER evaluation, monotone calibration, Optuna tuning | running the file calls `tune(...)` then `quick_eval_main()`; `main()` (corpus scoring) is defined but not called | `cache/globals.json`, lexicon, subject nouns, corpus, scored sample | `cache/ra_sentiment.csv`, `cache/globals.json` |
| `regression_sampler.py` | 209 | Picks 300 reviews for scoring: 4 groups × 3 periods × 3 sentiment bands, weighted by token influence (0.5), uncertainty (0.3) and rare-token flag (0.2), seed 42 | `main()` | sentiment CSV, corpus, lexicon, token cache | sample CSV, `sampled_regression_texts/`, token cache |
| `sample_analyser.py` | 79 | Asks GPT-4 for a 0–10 favourability score and writes it as a header into each sample file | `process_reviews("sampled_regression_texts")` | sample folder | same files, rewritten in place |
| `sample_lemma_counter.py` | 81 | Share of sample tokens with a non-zero lexicon score | `main()` | sample folder, lexicon | screen only |
| `fishers_weighting.py` | 479 | Grid search for the Fisher-z weighting by number of evaluative sentences (k, m, a), k-fold, Fisher-weighted Kendall tau | `main()` with options | sentiment CSV, scored sample | optional JSON export |
| `magnitude_regression.py` | 437 | Grid search for signed-power, z-gain and convex-blend magnitude correction | `main()` with options | same | optional JSON export |
| `error_regression.py` | 832 | Compares ten warp families (signed power, tanh, atanh, rational-quadratic, arcsin, signed exponential, three piecewise forms, power+atanh) with affine fit, stratified folds, predictive and magnitude metrics | `main()` with options | same | optional JSON export, optional CV predictions CSV |
| `tail_regression.py` | 570 | Joint optimisation of centre boost + asymmetric tail + tied affine with a tail-symmetry penalty | `main()` with options | same | optional JSON export, optional CV predictions CSV |
| `plot_eval_sents_vs_human_scores.py` | 755 | Compares Fisher weighting against five bias families (linear, quadratic, saturating, saturating-power, asymmetric): coarse then fine grid, bootstrap intervals for tau, random split, repeated k-fold, timing benchmark. Despite its name it draws no plots | `main()`, switches at top of file | same | screen only |
| `final_calibration.py` | 81 | One function, `_final_calibration_apply`, a seven-segment piecewise calibration with linear tails | cannot be imported or run as committed (see findings) | — | — |
| `ra_analysis_runner.py` | 1,402 | Part A: Spearman of model score vs sample score. Part B: descriptives, effect sizes, tests, ANOVA, Tukey, trends, regressions, distribution tests, favourability threshold and odds ratios. Part C: 20 numbered figure/analysis steps | `main()` with options, default runs A, B, C | sentiment CSV, corpus, scored sample | `analysis_outputs/` |
| `stat_tester.py` | 605 | Earlier form of Parts A and B with shorter group labels (`Cis→Cis` …) | `main()` with options, default `--run C` | same | `analysis_outputs/` |

## 4. Sentiment analyser (`review_analyser.py`) — mechanisms found

| Mechanism | Where | Notes |
|---|---|---|
| Custom lexicon keyed by `lemma_pos` | `load_lexicon`, `CustomVADER.apply_custom_sentiment_scores` | scores clipped to ±4; zero and null scores skipped |
| Positive/negative token scaling and offsets | `apply_custom_sentiment_scores` | `POS_TOKEN_SCALAR`, `NEG_TOKEN_SCALAR`, `POS_TOKEN_ADJ`, `NEG_TOKEN_ADJ` |
| Intensifiers and attenuators | same | VADER booster list re-keyed to `lemma_pos` through spaCy, plus lexicon `intensifier` / `attenuator` entries; `B_INCR`, `B_DECR` |
| Negation | same; `score_sentence` | VADER negation list plus lexicon `negator` entries; `n't` contractions split into word + `not`; `N_SCALAR` |
| Words kept in raw form | `KEEP_RAW` set | 19 function words plus all negators |
| Capitalisation emphasis | `C_INCR` | forced negative by the loader (see findings) |
| Quotation detection | `find_outer_quotes` (519 lines, 30 inner helpers) | ten quote pairs, apostrophe/elision/decade/prime/inch-mark handling, HTML guard, sentence and newline limits |
| Quotation typing and weighting | `score_sentence` | title, single word, short, passage, unknown; title quotes removed from scoring and boost the sentence; other quote types down-weighted by region |
| Region-weighted polarity | `CustomVADER.polarity_scores` | weighted pos/neg mass, neutral mass topped up |
| Compound formula | `polarity_scores` | `tanh(COMPOUND_ALPHA × (ln((pos+1e-6) / (NEGATIVE_WEIGHT×neg + NEUTRAL_WEIGHT×neu + 1e-6)) + BIAS))` |
| Artist/title name mention boost | `score_sentence` | `ARTIST_BOOST`, name tokens of 3+ characters |
| Subject-noun boost | `score_sentence` | nouns in subject, attribute, object or root roles; class weight × `SUBJECT_BOOST` |
| Sentence position in paragraph | `score_review` | first / last / only sentence multipliers, normalised |
| Paragraph position in review | `score_review` | first / last / only paragraph multipliers, normalised; only between first and last non-neutral paragraphs |
| Aggregation | `score_review` | token-count × position × sentence multiplier weights, paragraph averages then document average |
| Built-in calibration chain | `score_review` | Fisher weighting (k=0.30, m=13.5, a=2.425) → magnitude correction (p=0.66, a=0.66, β=0) → three-segment cubic scale calibration |
| Corpus scoring | `main()` | skips dates containing 2025; 12 output columns |
| Evaluation vs scored sample | `quick_eval_main()` | Spearman, Kendall tau-b, Pearson, RMSE, MAE, R², saturation, tie rate, sign recalls, scatter plot |
| Standard VADER baseline | `baseline_vader_eval_main()` | same statistics for unmodified VADER |
| Monotone calibrator | `calibration()` | isotonic + PCHIP, bagging, jitter, parameter grid search with k-fold |
| Parameter tuning | `tune()` | Optuna, NSGA-II multi-objective or TPE single objective, stratified folds on quantile bins, top-k ensemble, writes best values to `cache/globals.json` |

All 25 tunable values, their built-in defaults and the values currently stored in `cache/globals.json` are listed in section 6.

## 5. Statistical methods found

| Method | Location |
|---|---|
| Spearman correlation | runner/`stat_tester` Part A; temporal trends; `quick_eval_main` |
| Kendall tau-b (with guard for degenerate input) | `quick_eval_main`, `baseline_vader_eval_main`, `tune`, Fisher, magnitude, bias-family scripts |
| Fisher-weighted mean of fold taus | `fishers_weighting.fisher_weighted_tau` |
| Pearson correlation | `quick_eval_main`, `magnitude_regression`, error/tail regression |
| RMSE, MAE, R², explained variance | evaluation functions and all regression scripts |
| Lin's concordance coefficient, calibration slope/intercept | `error_regression`, `tail_regression` |
| Pairwise magnitude error, centre error, spread ratio, pair slope | `pairwise_dmse_magnitude`, `magnitude_metrics` (four scripts) |
| Balanced sign recall, negative/positive recall | Fisher, magnitude scripts; `quick_eval_main`; `tune` |
| Welch's t-test | Part B pairwise tests; Part C steps 3 and 4 |
| Mann–Whitney U | same places |
| Cohen's d, Hedges' g | `cohens_d`, `hedges_g` |
| Benjamini–Hochberg correction (hand-written) | `effect_and_tests`, per metric and test |
| Two-way ANOVA (type II) and Tukey HSD | `anova_and_tukey` |
| OLS with HC3 errors (simple; interaction + year + sentence count) | `regressions`; Part C centred model |
| Kolmogorov–Smirnov, Levene (median-centred) | `distribution_tests`; Part C step 10 |
| Favourability threshold from stratum medians (4 groups × 3 periods) | `compute_threshold_and_or` |
| Odds ratios with +0.5 correction and 95% interval | `compute_threshold_and_or`, `log_or_ci` |
| Wilson interval, bootstrap interval, ECDF | runner helpers, Part C |
| Wilcoxon signed-rank (within-author pairs) | Part C step 11 |
| Mixed-effects model (author random intercepts) | Part C step 12 |
| Binomial GLM for adjusted favourable shares | Part C step 20 |
| Linear regression of yearly means | `temporal_trends` |
| Bootstrap interval for tau; paired bootstrap for tau difference | `plot_eval_sents_vs_human_scores` |
| k-fold, stratified k-fold, repeated k-fold, random split, nested CV option | regression scripts, `tune`, `calibration` |

## 6. Configuration parameters

**Analyser values** (name: built-in default → value in `cache/globals.json`):
`B_INCR` 0.3 → 0.6; `B_DECR` −0.3 → −0.6; `C_INCR` 0.3 → 0.0; `N_SCALAR` −0.7 → −0.3; `FIRST_PARAGRAPH_MULT` 1.2 → 1.07; `LAST_PARAGRAPH_MULT` 1.5 → 1.635; `FIRST_SENT_PARAGRAPH_MULT` 1.2 → 1.045; `LAST_SENT_PARAGRAPH_MULT` 1.3 → 1.525; `ARTIST_BOOST` 2.0 → 1.765; `SUBJECT_BOOST` 1.2 → 1.335; `QUOTE_WORD_BOOST` 0.5 → 0.855; `QUOTE_SHORT_BOOST` 0.7 → 0.92; `QUOTE_PASSAGE_BOOST` 0.8 → 0.55; `QUOTE_TITLE_BOOST` 1.8 → 1.11; `QUOTE_TITLE_LEN_MIN` 1 → 2; `QUOTE_TITLE_LEN_MAX` 3 → 5; `TITLECASE_RATIO_THRESHOLD` 0.6 → not present under that name (file holds `QUOTE_TITLECASE_RATIO_THRESHOLD` 0.3); `NEG_TOKEN_SCALAR` 1.0 → 2.0; `POS_TOKEN_SCALAR` 1.0 → 1.6; `NEG_TOKEN_ADJ` 0.0 → 0.0; `POS_TOKEN_ADJ` 0.0 → 0.0; `COMPOUND_ALPHA` 1.11 → 0.6165; `NEGATIVE_WEIGHT` 1.42 → 1.365; `NEUTRAL_WEIGHT` 0.09 → 0.126; `BIAS` 0.0 → 0.01452.
`cache/globals_optimised.json` is identical to `cache/globals.json`.

**Other fixed settings:** spaCy model `en_core_web_sm` everywhere, with different disabled components per script; analyser batch size 32, 1 process; sampler batch size 64, 4 processes; scraper 2,000 per year, ID ranges for 2002–2024; GPT models `gpt-4o` (labelling, lexicon, subject nouns) and `gpt-4` (sample scoring), temperatures 0.4, 0.4, 0.5, 0.0; lexicon builder 3 retries; sampler N=300, seed 42, tail frequency 10, weights 0.5/0.3/0.2; runner favourability constant 0.1137 and colour palette; bias-family script: 50+ grid and switch constants, bootstrap 2,000, seed 123, 5×5 folds.

**Command-line options** (number of options defined): `error_regression.py` 23, `tail_regression.py` 32, `magnitude_regression.py` 24, `fishers_weighting.py` 17, `ra_analysis_runner.py` 9, `stat_tester.py` 8. Every option name and default will be captured verbatim from each script's `--help` output in Stage 0 of the plan and compared again after the move.

## 7. Dependencies and external services

Third-party packages imported: `spacy` (+ model `en_core_web_sm`), `vaderSentiment`, `nltk` (sentence tokeniser and its own VADER copy, in `corpus_miner.py`), `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `optuna`, `matplotlib`, `beautifulsoup4`, `requests`, `openai`.
No version information exists anywhere in the repository. The file header of the runner says Python 3.11.

External services: Resident Advisor website (`review_scraper.py`), OpenAI chat completions (`review_labeller.py`, `lexicon_builder.py`, `subject_noun_classifier.py`, `sample_analyser.py`).

## 8. Data, intermediate files and results

| Path | Content | Produced by | Used by |
|---|---|---|---|
| `reviews/` (20,053) | raw reviews with header | scraper | labeller |
| `cache/scrape_cache.json`, `skipped_reviews.txt` (16,432 lines), `soft_warnings.txt` | scraper progress and logs | scraper | scraper |
| `cache/label_cache.json` (20,054 keys) | author gender, artist name, artist gender | labeller | miner |
| `cache/corpus_cache.json` (20,053) | labels + cleaned text | miner | analyser, sampler, coverage, runner |
| `cache/aggregate_cache.json` (20,053) | as above plus `aggregate_score` | **no script in the repository** | **no script in the repository** |
| `cache/corpus_mining.json` | 5 word classes with counts, default scores, examples | miner | lexicon builder, subject-noun classifier, coverage |
| `cache/lexicon_cache.json` (14,762 rows) | scored lexicon with rationale | builder, checker, restore | analyser, sampler, coverage, counter |
| `cache/vader_custom_lexicon.txt` (12,034 lines) | VADER-format lexicon | builder | restore |
| `cache/subject_nouns.json` (1,544 nouns in 4 classes) | subject-noun weights | classifier | analyser |
| `cache/globals.json`, `globals_optimised.json` | tuned analyser values | `tune()` | analyser |
| `cache/ra_sentiment.csv` (20,052 rows) | scores per review | analyser `main()` | sampler, regressions, runner |
| `cache/tokens_cache.pkl` (71 MB) | token lists | sampler | sampler |
| `cache/impact_stratified_sample.csv` (300) | chosen sample | sampler | — |
| `gold_sampled_regression_texts/` (300) | scored sample texts | not produced under this name by any script | evaluation, regressions, runner |
| `analysis_outputs/part_A` | 2 unmatched-key lists | runner | — |
| `analysis_outputs/part_B` | 11 tables, each as CSV and Markdown | runner | — |
| `analysis_outputs/part_C` | figures 01–11, 15, 17, 19 and a mixed-model error note | runner | — |
| `analysis_outputs/Figure_1.png`, `Figure_2.png` | unlabelled figures | not written by any script | — |

Folders named in code but absent from the repository: `gendered_reviews/`, `cache/gendered_reviews/`, `sampled_regression_texts/`.

## 9. Experiments and alternative implementations

| Family | Implementations found |
|---|---|
| Weighting by evaluative-sentence count | `fishers_weighting.py`; five bias families in `plot_eval_sents_vs_human_scores.py`; fixed version inside `score_review` |
| Magnitude correction | `magnitude_regression.py` (power, z-gain, blend); fixed version inside `score_review` |
| Error/shape correction | `error_regression.py` (ten warp families) |
| Tail correction | `tail_regression.py` (joint centre + asymmetric tail, with legacy comparison values) |
| Final calibration | `final_calibration.py` (seven-segment piecewise); three-segment cubic inside `score_review`; `calibration()` monotone calibrator; commented-out Fisher affine fit after `calibration()` |
| Parameter tuning | `tune()` multi-objective and single-objective modes, nested option |
| Baselines | `baseline_vader_eval_main()` (standard VADER), `quick_eval_main()` (custom) |
| Coverage | `coverage_tester.py` (corpus), `sample_lemma_counter.py` (sample) |
| Scored-sample comparison | runner Part A, `quick_eval_main`, all regression scripts |
| Group statistics | `ra_analysis_runner.py` (current labels, Parts A–C), `stat_tester.py` (earlier labels, Parts A–B) |

Duplicate helper functions across files (compared structurally): 21 are identical copies; 13 share a name but differ in body (for example `load_joined` has 4 versions, `kfold_indices` 3, `pairwise_dmse_magnitude` 3, `read_score` 2, `signed_power` 2). The differing versions are treated as separate features.


## Appendix A — every function, class and module-level setting (generated from the code)

Line ranges refer to the files at commit `fe9954de`. Credential values are withheld.


### `corpus_miner.py`

- Lines: 235; entry point: none — statements run when the file is imported or executed
- Imports: bs4, collections, json, nltk, os, random, spacy
- Module-level settings and state:
  - `GENDER_CACHE_FILE = 'cache/label_cache.json'`
  - `REVIEWS_FOLDER = 'cache/gendered_reviews'`
  - `CORPUS_CACHE_FILE = 'cache/corpus_cache.json'`
  - `CORPUS_OUTPUT_FILE = 'cache/corpus_mining.json'`
  - `nlp = spacy.load('en_core_web_sm', disable=['ner', 'textcat'])`
  - `vader = SentimentIntensityAnalyzer()`
  - `adj_reviews = defaultdict(set)`
  - `adv_reviews = defaultdict(set)`
  - `noun_reviews = defaultdict(set)`
  - `verb_reviews = defaultdict(set)`
  - `subject_noun_reviews = defaultdict(set)`
  - `adj_samples = defaultdict(lambda: create_sample_dict())`
  - `adv_samples = defaultdict(lambda: create_sample_dict())`
  - `noun_samples = defaultdict(lambda: create_sample_dict())`
  - `verb_samples = defaultdict(lambda: create_sample_dict())`
  - `subject_noun_samples = defaultdict(lambda: create_sample_dict())`
  - `group_flinta = {}`
  - `group_cismale = {}`
  - `sampled_reviews = []`
  - `review_group = {}`
  - `texts = [data['processed_content'] for _, data in sampled_reviews]`
  - `ids = [doc_id.split('::')[0] for doc_id, _ in sampled_reviews]`
  - `results = {'adjectives': prepare_output(adj_reviews, adj_samples, pos='ADJ'), 'adverbs': prepare_output(adv_reviews, ...`
- Functions:
  - `get_vader_score(word)  [L22-26]`
  - `create_sample_dict()  [L28-30]`
  - `prepare_output(word_dict, sample_dict, pos=None)  [L191-215]`

### `coverage_tester.py`

- Lines: 170; entry point: `if __name__ == "__main__"` guard
- Imports: collections, json, matplotlib, pathlib, spacy, typing
- Module-level settings and state:
  - `CORPUS_CACHE = 'cache/corpus_cache.json'`
  - `LEXICON_CACHE = 'cache/lexicon_cache.json'`
  - `MINING_JSON = 'cache/corpus_mining.json'`
  - `USE_LEXICON = True`
  - `THRESHOLDS = [1, 5, 10, 20]`
  - `GENDER_MAP = {'FLINTA': 'FLINTA', 'FLINTA Group': 'FLINTA', 'Cisgender Man': 'Cis-Male', 'Male Group': 'Cis-Male'}`
- Functions:
  - `load_json(path)  [L25-27]`
  - `mined_sets_from_lexicon(rows)  [L29-36]`
  - `mined_sets_from_mining(mined)  [L38-45]`
  - `percent(n, d)  [L47-48]`
  - `analyze(corpus, mined_sets)  [L51-151]`
  - `main()  [L153-167]`

### `error_regression.py`

- Lines: 832; entry point: `if __name__ == "__main__"` guard
- Imports: __future__, argparse, dataclasses, json, math, numpy, pandas, pathlib, re, scipy, sys, typing
- Module-level settings and state:
  - `TEXTS_DIR = Path('gold_sampled_regression_texts')`
  - `CSV_PATH = Path('cache/ra_sentiment.csv')`
  - `SCORE_RE = re.compile('^\\s*Score:\\s*([-+]?\\d*\\.?\\d+)\\s*$')`
- Class `Candidate` [L64–67]
- Functions:
  - `reviewid_key(s)  [L17-17]`
  - `filename_key(s)  [L18-18]`
  - `read_score(p)  [L20-32]`
  - `load_joined()  [L34-60]`
  - `signed_power(s, p)  [L69-70]`
  - `tanh_warp(s, k)  [L72-74]`
  - `atanh_norm(s, alpha)  [L76-82]`
  - `rational_quad_norm(s, g)  [L84-90]`
  - `arcsin_norm(s, beta)  [L92-98]`
  - `signed_exp(s, k)  [L100-104]`
  - `piecewise_hinge_norm(s, c, m_edge)  [L106-115]`
  - `piecewise_center_boost_norm(s, c, m_center, m_edge)  [L117-126]`
  - `piecewise_tail_boost_asym_norm(u, c_tail, m_mid, m_tail_pos, m_tail_neg)  [L128-158]`
  - `signed_power_atanh_norm(s, p, alpha)  [L160-161]`
  - `kfold_indices(n, k, seed)  [L164-172]`
  - `kfold_indices_stratified_by_abs_s(s, k, seed, n_bins=10)  [L174-195]`
  - `fit_affine_nonneg(u, y)  [L197-205]`
  - `_safe_corr(x, y)  [L207-209]`
  - `_lin_ccc(x, y)  [L211-217]`
  - `_explained_variance(y, yhat)  [L219-222]`
  - `_calibration(y, yhat)  [L224-231]`
  - `metrics_predictive(y_true, y_pred)  [L233-267]`
  - `_make_pair_indices(n, n_pairs, seed)  [L270-274]`
  - `pairwise_dmse_magnitude(y, u, n_pairs, i1=None, i2=None, k=None)  [L276-293]`
  - `magnitude_metrics(y, u, k_for_spread=None)  [L295-309]`
  - `build_grid(dense_power, widen)  [L312-353]`
  - `main()  [L356-829]`

### `final_calibration.py`

Cannot be parsed as committed (unexpected indent at line 3). Contains one function: `_final_calibration_apply(u, base_cubic)`.


### `fishers_weighting.py`

- Lines: 479; entry point: `if __name__ == "__main__"` guard
- Imports: __future__, argparse, json, math, numpy, pandas, pathlib, re, scipy, sys, typing
- Module-level settings and state:
  - `TEXTS_DIR = Path('gold_sampled_regression_texts')`
  - `CSV_PATH = Path('cache/ra_sentiment.csv')`
  - `SCORE_RE = re.compile('^\\s*Score:\\s*([-+]?\\d*\\.?\\d+)\\s*$')`
- Functions:
  - `reviewid_key(s)  [L17-18]`
  - `filename_key(s)  [L20-21]`
  - `read_score(p)  [L23-38]`
  - `load_joined()  [L40-78]`
  - `_sigmoid(x)  [L83-84]`
  - `fisher_weight_transform_from_z(z, eval_sents, k, m, a=1.0)  [L86-92]`
  - `fisher_weight_transform(compound, eval_sents, k, m, a=1.0)  [L94-98]`
  - `kfold_indices(n, k, seed)  [L101-110]`
  - `_make_pair_indices(n, n_pairs, seed)  [L112-116]`
  - `pairwise_dmse_magnitude(y, u, n_pairs=50000, k=None, i1=None, i2=None)  [L118-132]`
  - `magnitude_metrics(y, u, k_for_spread=None)  [L134-144]`
  - `kendall_tau_safe(y, u)  [L146-149]`
  - `rmse(y, u)  [L151-152]`
  - `mae(y, u)  [L154-155]`
  - `balanced_sign_recall(y, u, eps=0.1)  [L157-164]`
  - `fisher_weighted_tau(tau_list, fold_ns)  [L166-177]`
  - `evaluate_fisher(y, s, es, kfold, seed, dmse_pairs, w_rmse, w_mae, w_sign_miss, w_log_k, w_spread, a_min, a_max, a_steps)  [L180-288]`
  - `main()  [L291-476]`

### `lexicon_builder.py`

- Lines: 201; entry point: `if __name__ == "__main__"` guard
- Imports: json, openai, os, re, time, typing
- Module-level settings and state:
  - `INPUT_JSON = 'cache/corpus_mining.json'`
  - `OUTPUT_JSON = 'cache/lexicon_cache.json'`
  - `OUTPUT_LEXICON = 'cache/vader_custom_lexicon.txt'`
  - `MODEL_NAME = 'gpt-4o'`
  - `TEMPERATURE = 0.4`
  - `MAX_RETRIES = 3`
  - `OPENAI_API_KEY = '<withheld: hard-coded credential>`
  - `client = OpenAI(api_key=OPENAI_API_KEY)`
  - `SYSTEM_PROMPT = 'You are refining VADER’s lexicon to gauge how positively Resident Advisor (RA) electronic music reviews (2...`
  - `POS_MAP = {'adjectives': 'ADJ', 'adverbs': 'ADV', 'nouns': 'NOUN', 'verbs': 'VERB', 'subject_nouns': 'NOUN'}`
- Functions:
  - `flatten(data)  [L78-95]`
  - `gpt_call(messages)  [L97-107]`
  - `main()  [L109-198]`

### `lexicon_checker.py`

- Lines: 36; entry point: none — statements run when the file is imported or executed
- Imports: json
- Module-level settings and state:
  - `BACKUP_JSON = 'cache/lexicon_cache.json'`
  - `OUTPUT_JSON = 'cache/lexicon_cache.json'`

### `magnitude_regression.py`

- Lines: 437; entry point: `if __name__ == "__main__"` guard
- Imports: __future__, argparse, json, math, numpy, pandas, pathlib, re, scipy, sys, typing
- Module-level settings and state:
  - `TEXTS_DIR = Path('gold_sampled_regression_texts')`
  - `CSV_PATH = Path('cache/ra_sentiment.csv')`
  - `SCORE_RE = re.compile('^\\s*Score:\\s*([-+]?\\d*\\.?\\d+)\\s*$')`
- Functions:
  - `reviewid_key(s)  [L16-16]`
  - `filename_key(s)  [L17-17]`
  - `read_score(p)  [L19-31]`
  - `load_joined()  [L33-64]`
  - `signed_power(u0, p)  [L67-70]`
  - `z_gain(u, a)  [L72-75]`
  - `power_then_zgain(u0, p, a)  [L77-81]`
  - `convex_blend(u_trans, u0, beta)  [L83-91]`
  - `kfold_indices(n, k, seed)  [L94-102]`
  - `_make_pair_indices(n, n_pairs, seed)  [L104-106]`
  - `pairwise_dmse_magnitude(y, u, n_pairs=50000, k=None, i1=None, i2=None)  [L108-122]`
  - `magnitude_metrics(y, u, k_for_spread=None)  [L124-134]`
  - `kendall_tau_safe(y, u)  [L136-139]`
  - `pearson_safe(y, u)  [L141-147]`
  - `rmse(y, u)  [L149-150]`
  - `mae(y, u)  [L152-153]`
  - `balanced_sign_recall(y, u)  [L155-160]`
  - `evaluate_power_z_grid(y, u0, kfold, seed, dmse_pairs, p_vals, a_vals, b_vals, w_dmse, w_cmse, w_spread, w_pearson, w_rmse, w_sign_miss, w_k)  [L163-245]`
  - `main()  [L248-434]`

### `plot_eval_sents_vs_human_scores.py`

- Lines: 755; entry point: `if __name__ == "__main__"` guard
- Imports: __future__, numpy, pandas, pathlib, re, scipy, sys, time
- Module-level settings and state:
  - `TEXTS_DIR = Path('gold_sampled_regression_texts')`
  - `CSV_PATH = Path('cache/ra_sentiment.csv')`
  - `ENABLE = {'fisher': True, 'linear': False, 'quadratic': False, 'sat': False, 'satp': False, 'asym': False}`
  - `RUN_BENCH = True`
  - `DO_BOOTSTRAP = True`
  - `RUN_RANDOM_SPLIT = True`
  - `RUN_CV = True`
  - `TOP_K_FINE_BIAS = 2`
  - `USE_DELTA_OVER_BASE = True`
  - `MIN_COARSE_DELTA = 0.0`
  - `K_GRID_A = np.round(np.arange(0.6, 1.61, 0.1), 2)`
  - `M_GRID_A = np.round(np.arange(7.0, 10.1, 0.5), 2)`
  - `BETA1_LIN_A = np.round(np.arange(-0.2, 0.201, 0.02), 3)`
  - `BETA1_QUAD_A = np.round(np.arange(-0.2, 0.201, 0.03), 3)`
  - `BETA2_QUAD_A = np.round(np.arange(-0.02, 0.0201, 0.004), 3)`
  - `BETA_SAT_A = np.round(np.arange(0.04, 0.161, 0.02), 2)`
  - `ALPHA_SAT_A = np.round(np.arange(0.8, 1.41, 0.1), 2)`
  - `P_POW_A = np.round(np.array([0.6, 0.8, 1.0, 1.2, 1.5]), 2)`
  - `BETA_POW_A = BETA_SAT_A`
  - `ALPHA_POW_A = ALPHA_SAT_A`
  - `BETA_POS_ASYM_A = np.round(np.arange(0.04, 0.161, 0.02), 2)`
  - `BETA_NEG_ASYM_A = np.round(np.arange(0.04, 0.161, 0.02), 2)`
  - `ALPHA_ASYM_A = np.round(np.arange(0.8, 1.41, 0.1), 2)`
  - `(K_FINE_HALF, K_FINE_STEP) = (0.15, 0.02)`
  - `(M_FINE_HALF, M_FINE_STEP) = (0.4, 0.1)`
  - `(BETA_FINE_HALF, BETA_FINE_STEP) = (0.03, 0.005)`
  - `(BETA1_FINE_HALF, BETA1_FINE_STEP) = (0.05, 0.01)`
  - `(BETA2_FINE_HALF, BETA2_FINE_STEP) = (0.01, 0.002)`
  - `(ALPHA_FINE_HALF, ALPHA_FINE_STEP) = (0.2, 0.05)`
  - `(P_FINE_HALF, P_FINE_STEP) = (0.2, 0.1)`
  - `(K_CV_HALF, K_CV_STEP) = (0.1, 0.1)`
  - `(M_CV_HALF, M_CV_STEP) = (0.25, 0.25)`
  - `(BETA_CV_HALF, BETA_CV_STEP) = (0.02, 0.01)`
  - `(BETA1_CV_HALF, BETA1_CV_STEP) = (0.05, 0.02)`
  - `(BETA2_CV_HALF, BETA2_CV_STEP) = (0.01, 0.004)`
  - `(ALPHA_CV_HALF, ALPHA_CV_STEP) = (0.1, 0.05)`
  - `(P_CV_HALF, P_CV_STEP) = (0.1, 0.1)`
  - `(K_MIN, K_MAX) = (0.2, 5.0)`
  - `(M_MIN, M_MAX) = (0.0, 50.0)`
  - `(BETA_MIN, BETA_MAX) = (-0.5, 0.5)`
  - `(BETA0_MIN, BETA0_MAX) = (0.0, 0.5)`
  - `(ALPHA_MIN, ALPHA_MAX) = (0.2, 3.0)`
  - `(P_MIN, P_MAX) = (0.3, 4.0)`
  - `CONF = 0.95`
  - `B = 2000`
  - `SEED = 123`
  - `TEST_FRACTION = 0.2`
  - `CV_FOLDS = 5`
  - `CV_REPEATS = 5`
  - `SCORE_RE = re.compile('^\\s*Score:\\s*([-+]?\\d*\\.?\\d+)\\s*$')`
  - `BIAS_ANCHOR_ES0 = 0.0`
- Functions:
  - `reviewid_key(s)  [L110-110]`
  - `filename_key(s)  [L111-111]`
  - `read_score(p)  [L113-128]`
  - `load_joined()  [L130-161]`
  - `grid_around(center, half, step, lo, hi)  [L164-169]`
  - `sigmoid(z)  [L171-173]`
  - `kendall(a, b)  [L175-177]`
  - `fisher_adjust(c, es, k, m)  [L180-184]`
  - `bias_linear(es, m, beta1, es0=BIAS_ANCHOR_ES0)  [L188-190]`
  - `bias_quadratic(es, m, beta1, beta2, es0=BIAS_ANCHOR_ES0)  [L192-195]`
  - `bias_saturating(es, m, beta, alpha, es0=BIAS_ANCHOR_ES0)  [L197-200]`
  - `bias_saturating_power(es, m, beta, alpha, p, es0=BIAS_ANCHOR_ES0)  [L202-207]`
  - `bias_asymmetric(es, m, c, beta_pos, beta_neg, alpha, es0=BIAS_ANCHOR_ES0)  [L209-215]`
  - `apply_bias(c, es, k, m, bias_val)  [L217-220]`
  - `better_base(a, b)  [L223-226]`
  - `better_lin(a, b)  [L228-233]`
  - `better_quad(a, b)  [L235-242]`
  - `better_sat(a, b)  [L244-252]`
  - `better_pow(a, b)  [L254-264]`
  - `better_asym(a, b)  [L266-278]`
  - `search_fisher(df, k_grid, m_grid)  [L281-292]`
  - `search_linear(df, k_grid, m_grid, beta1_grid)  [L294-306]`
  - `search_quadratic(df, k_grid, m_grid, beta1_grid, beta2_grid)  [L308-321]`
  - `search_saturating(df, k_grid, m_grid, beta_grid, alpha_grid)  [L323-336]`
  - `search_power_saturating(df, k_grid, m_grid, beta_grid, alpha_grid, p_grid)  [L338-353]`
  - `search_asymmetric(df, k_grid, m_grid, beta_pos_grid, beta_neg_grid, alpha_grid)  [L355-370]`
  - `bootstrap_tau(yhat, y, B=B, conf=CONF, seed=SEED)  [L373-382]`
  - `paired_bootstrap_delta_tau(yhat_new, yhat_base, y, B=B, conf=CONF, seed=SEED)  [L384-392]`
  - `random_train_test_split(df, test_fraction=TEST_FRACTION, seed=SEED)  [L395-402]`
  - `kfold_indices(n, k, repeats, seed)  [L404-414]`
  - `time_one_family(df)  [L417-431]`
  - `rank_for_fine(coarse_results, fisher_tau)  [L434-445]`
  - `build_fine_grids_from_winner(fam, winner)  [L447-474]`
  - `family_predict(fam, params, cp, es)  [L476-489]`
  - `main()  [L492-752]`

### `ra_analysis_runner.py`

- Lines: 1402; entry point: `if __name__ == "__main__"` guard
- Imports: __future__, argparse, csv, dataclasses, json, logging, math, matplotlib, numpy, pandas, pathlib, re, scipy, statsmodels, sys, typing, warnings
- Module-level settings and state:
  - `plt = None`
  - `pd.options.mode.copy_on_write = True`
  - `FAV_THRESHOLD = 0.1137`
  - `PALETTE = {'Cisgender Man': '#6390F8', 'FLINTA': '#EB63F8'}`
  - `CELL_ORDER = ['Cisgender Man→Cisgender Man', 'Cisgender Man→FLINTA', 'FLINTA→Cisgender Man', 'FLINTA→FLINTA']`
- Class `SpearmanResult` [L211–216]
- Class `ThresholdInfo` [L287–290]
- Functions:
  - `norm_id(raw)  [L81-86]`
  - `describe_series(s)  [L89-103]`
  - `cohens_d(x, y)  [L106-118]`
  - `hedges_g(x, y)  [L121-129]`
  - `clean_xy(x, y)  [L132-135]`
  - `simplify_gender(g)  [L138-150]`
  - `ensure_outdir(path)  [L153-154]`
  - `save_table(df, outdir, name)  [L157-165]`
  - `wilson_ci(successes, n, alpha=0.05)  [L168-176]`
  - `log_or_ci(a, b, c, d, alpha=0.05)  [L179-191]`
  - `bootstrap_ci(diff_values, alpha=0.05)  [L194-197]`
  - `ecdf(arr)  [L200-203]`
  - `run_spearman(txt_dir, csv_path, outdir)  [L219-279]`
  - `load_core(csv_path, corpus_json)  [L293-367]`
  - `filter_valid_groups(df)  [L370-372]`
  - `descriptive_tables(df, outdir)  [L375-385]`
  - `effect_and_tests(df, outdir)  [L388-428]`
  - `anova_and_tukey(df, outdir)  [L431-469]`
  - `temporal_trends(df, outdir)  [L472-487]`
  - `regressions(df, outdir)  [L490-501]`
  - `distribution_tests(df, outdir)  [L504-522]`
  - `compute_threshold_and_or(df, txt_dir, outdir)  [L525-620]`
  - `maybe_plots(df, outdir, make_plots)  [L623-655]`
  - `_ensure_matplotlib()  [L662-666]`
  - `_fig(outdir, name, dpi=160)  [L669-675]`
  - `_twiny_bars(ax, x, n_values, color='#BBBBBB', alpha=0.3)  [L678-683]`
  - `_rolling_ci(df_stats, window=3)  [L686-706]`
  - `_group_year_stats(df, by)  [L709-714]`
  - `_greyout_mask(ax, years, n_values, threshold=20)  [L717-721]`
  - `_recent_filter(df)  [L724-726]`
  - `run_part_c(args)  [L729-1305]`
  - `run_part_a(args)  [L1312-1317]`
  - `run_part_b(args)  [L1320-1362]`
  - `build_parser()  [L1365-1378]`
  - `main(argv=None)  [L1381-1398]`

### `regression_sampler.py`

- Lines: 209; entry point: `if __name__ == "__main__"` guard
- Imports: json, math, numpy, os, pandas, pickle, random, re, spacy, time
- Module-level settings and state:
  - `RA_CSV = 'cache/ra_sentiment.csv'`
  - `CORPUS_JSON = 'cache/corpus_cache.json'`
  - `LEXICON_JSON = 'cache/lexicon_cache.json'`
  - `TOKENS_CACHE = 'cache/tokens_cache.pkl'`
  - `OUTPUT_SAMPLE_CSV = 'cache/impact_stratified_sample.csv'`
  - `TEXT_FOLDER = 'sampled_regression_texts'`
  - `N_TOTAL = 300`
  - `RANDOM_SEED = 42`
  - `TAIL_FREQ_THRESH = 10`
  - `ALPHA = 0.5`
  - `BETA = 0.3`
  - `GAMMA = 0.2`
  - `SPACY_MODEL = 'en_core_web_sm'`
  - `BATCH_SIZE = 64`
  - `N_PROCESS = 4`
- Functions:
  - `print_progress(stage, current, total, start_time)  [L47-54]`
  - `main()  [L57-206]`

### `restore_modifiers.py`

- Lines: 82; entry point: `if __name__ == "__main__"` guard
- Imports: json, pathlib, re, unicodedata
- Module-level settings and state:
  - `TXT_PATH = Path('cache/vader_custom_lexicon.txt')`
  - `JSON_PATH = Path('cache/lexicon_cache.json')`
- Functions:
  - `normalise(tok)  [L24-28]`
  - `load_modifier_map(path)  [L31-43]`
  - `main()  [L47-78]`

### `review_analyser.py`

- Lines: 2392; entry point: `if __name__ == "__main__"` guard
- Imports: csv, dataclasses, gc, itertools, json, math, matplotlib, numpy, optuna, os, pathlib, random, re, scipy, sklearn, spacy, typing, vaderSentiment, warnings
- Module-level settings and state:
  - `_BASE_NEGATE = tuple(vs.NEGATE)`
  - `_BASE_BOOSTER = dict(vs.BOOSTER_DICT)`
  - `_BASE_SENTIMENT_LADEN_IDIOMS = dict(vs.SENTIMENT_LADEN_IDIOMS)`
  - `_BASE_SPECIAL_CASES = dict(vs.SPECIAL_CASES)`
  - `_BOOSTER_KEY_CACHE = None`
  - `GLOBALS_PATH = 'cache/globals.json'`
  - `LEXICON_PATH = 'cache/lexicon_cache.json'`
  - `SUBJECTS_PATH = 'cache/subject_nouns.json'`
  - `CORPUS_PATH = 'cache/corpus_cache.json'`
  - `OUTPUT_CSV_PATH = 'cache/ra_sentiment.csv'`
  - `_DEFAULT_B_INCR = 0.3`
  - `_DEFAULT_B_DECR = -0.3`
  - `_DEFAULT_C_INCR = 0.3`
  - `_DEFAULT_N_SCALAR = -0.7`
  - `_DEFAULT_FIRST_PARAGRAPH_MULT = 1.2`
  - `_DEFAULT_LAST_PARAGRAPH_MULT = 1.5`
  - `_DEFAULT_FIRST_SENT_PARAGRAPH_MULT = 1.2`
  - `_DEFAULT_LAST_SENT_PARAGRAPH_MULT = 1.3`
  - `_DEFAULT_ARTIST_BOOST = 2.0`
  - `_DEFAULT_SUBJECT_BOOST = 1.2`
  - `_DEFAULT_QUOTE_WORD_BOOST = 0.5`
  - `_DEFAULT_QUOTE_SHORT_BOOST = 0.7`
  - `_DEFAULT_QUOTE_PASSAGE_BOOST = 0.8`
  - `_DEFAULT_QUOTE_TITLE_BOOST = 1.8`
  - `_DEFAULT_QUOTE_TITLE_LEN_MIN = 1`
  - `_DEFAULT_QUOTE_TITLE_LEN_MAX = 3`
  - `_DEFAULT_TITLECASE_RATIO_THRESHOLD = 0.6`
  - `_DEFAULT_NEG_TOKEN_SCALAR = 1.0`
  - `_DEFAULT_POS_TOKEN_SCALAR = 1.0`
  - `_DEFAULT_NEG_TOKEN_ADJ = 0.0`
  - `_DEFAULT_POS_TOKEN_ADJ = 0.0`
  - `_DEFAULT_COMPOUND_ALPHA = 1.11`
  - `_DEFAULT_NEGATIVE_WEIGHT = 1.42`
  - `_DEFAULT_NEUTRAL_WEIGHT = 0.09`
  - `_DEFAULT_BIAS = 0.0`
  - `_globals = _load_globals(GLOBALS_PATH)`
  - `B_INCR = abs(_globals.get('B_INCR', _DEFAULT_B_INCR))`
  - `B_DECR = -abs(_globals.get('B_DECR', _DEFAULT_B_DECR))`
  - `C_INCR = -abs(_globals.get('C_INCR', _DEFAULT_C_INCR))`
  - `N_SCALAR = -abs(_globals.get('N_SCALAR', _DEFAULT_N_SCALAR))`
  - `FIRST_PARAGRAPH_MULT = abs(_globals.get('FIRST_PARAGRAPH_MULT', _DEFAULT_FIRST_PARAGRAPH_MULT))`
  - `LAST_PARAGRAPH_MULT = abs(_globals.get('LAST_PARAGRAPH_MULT', _DEFAULT_LAST_PARAGRAPH_MULT))`
  - `FIRST_SENT_PARAGRAPH_MULT = abs(_globals.get('FIRST_SENT_PARAGRAPH_MULT', _DEFAULT_FIRST_SENT_PARAGRAPH_MULT))`
  - `LAST_SENT_PARAGRAPH_MULT = abs(_globals.get('LAST_SENT_PARAGRAPH_MULT', _DEFAULT_LAST_SENT_PARAGRAPH_MULT))`
  - `ARTIST_BOOST = abs(_globals.get('ARTIST_BOOST', _DEFAULT_ARTIST_BOOST))`
  - `SUBJECT_BOOST = abs(_globals.get('SUBJECT_BOOST', _DEFAULT_SUBJECT_BOOST))`
  - `QUOTE_WORD_BOOST = abs(_globals.get('QUOTE_WORD_BOOST', _DEFAULT_QUOTE_WORD_BOOST))`
  - `QUOTE_SHORT_BOOST = abs(_globals.get('QUOTE_SHORT_BOOST', _DEFAULT_QUOTE_SHORT_BOOST))`
  - `QUOTE_PASSAGE_BOOST = abs(_globals.get('QUOTE_PASSAGE_BOOST', _DEFAULT_QUOTE_PASSAGE_BOOST))`
  - `QUOTE_TITLE_BOOST = abs(_globals.get('QUOTE_TITLE_BOOST', _DEFAULT_QUOTE_TITLE_BOOST))`
  - `QUOTE_TITLE_LEN_MIN = abs(_globals.get('QUOTE_TITLE_LEN_MIN', _DEFAULT_QUOTE_TITLE_LEN_MIN))`
  - `QUOTE_TITLE_LEN_MAX = abs(_globals.get('QUOTE_TITLE_LEN_MAX', _DEFAULT_QUOTE_TITLE_LEN_MAX))`
  - `TITLECASE_RATIO_THRESHOLD = abs(_globals.get('TITLECASE_RATIO_THRESHOLD', _DEFAULT_TITLECASE_RATIO_THRESHOLD))`
  - `NEG_TOKEN_SCALAR = abs(_globals.get('NEG_TOKEN_SCALAR', _DEFAULT_NEG_TOKEN_SCALAR))`
  - `POS_TOKEN_SCALAR = abs(_globals.get('POS_TOKEN_SCALAR', _DEFAULT_POS_TOKEN_SCALAR))`
  - `NEG_TOKEN_ADJ = abs(_globals.get('NEG_TOKEN_ADJ', _DEFAULT_NEG_TOKEN_ADJ))`
  - `POS_TOKEN_ADJ = abs(_globals.get('POS_TOKEN_ADJ', _DEFAULT_POS_TOKEN_ADJ))`
  - `COMPOUND_ALPHA = abs(_globals.get('COMPOUND_ALPHA', _DEFAULT_COMPOUND_ALPHA))`
  - `NEGATIVE_WEIGHT = abs(_globals.get('NEGATIVE_WEIGHT', _DEFAULT_NEGATIVE_WEIGHT))`
  - `NEUTRAL_WEIGHT = abs(_globals.get('NEUTRAL_WEIGHT', _DEFAULT_NEUTRAL_WEIGHT))`
  - `BIAS = abs(_globals.get('BIAS', _DEFAULT_BIAS))`
  - `SPACY_MODEL = 'en_core_web_sm'`
  - `SPACY_DISABLES = ['ner', 'textcat', 'entity_ruler']`
  - `BATCH_SIZE = 32`
  - `N_PROCESS = 1`
- Class `CustomVADER`(SentimentIntensityAnalyzer) [L721–1090]
  - `apply_custom_sentiment_scores(self, lexicon_override, modifier_overrides) [L722-769]`
  - `__init__(self, lexicon_override=None, modifier_overrides=None, subject_weights=None, nlp=None) [L771-784]`
  - `polarity_scores(self, text, weighted_text=None) [L786-809]`
  - `score_sentence(self, sent, name_tokens='', quote_spans=()) [L811-971]`
  - `score_review(self, doc, name_tokens='') [L974-1090]`
- Functions:
  - `_build_booster_key_cache(nlp)  [L19-28]`
  - `_load_globals(path)  [L64-100]`
  - `load_lexicon(path)  [L136-157]`
  - `load_subject_nouns(path)  [L159-170]`
  - `load_corpus(path)  [L172-197]`
  - `find_outer_quotes(text)  [L200-718]`
  - `main()  [L1093-1138]`
  - `plot_pred_vs_gold(y_true, y_pred, title='Model vs Human Scores')  [L1144-1173]`
  - `quick_eval_main()  [L1175-1354]`
  - `calibration()  [L1361-1705]`
  - `baseline_vader_eval_main()  [L1723-1870]`
  - `tune(n_splits_outer=5, n_splits_inner=3, nested=False, shuffle=True, random_state=82332, n_trials=120, multi_objective=True, w_tau=1.0, w_rmse=0.15, w_signrecall=0.1, tie_rate_penalty=0.02, target_pred_std_frac=0.5, var_reg_alpha=0.01, ensemble_top_k=5, n_quantile_bins=6, min_bin_size=3, y_bins_fallback=(-1.0, -0.25, 0.0, 0.25, 0.5, 1.01))  [L1875-2350]`

### `review_labeller.py`

- Lines: 185; entry point: `if __name__ == "__main__"` guard
- Imports: json, openai, os, re, time
- Module-level settings and state:
  - `REVIEW_FOLDER = 'reviews'`
  - `CACHE_FILE = 'cache/label_cache.json'`
  - `GENDERED_REVIEW_FOLDER = 'gendered_reviews'`
  - `API_KEY = '<withheld: hard-coded credential>`
  - `MODEL_NAME = 'gpt-4o'`
  - `client = OpenAI(api_key=API_KEY)`
- Functions:
  - `extract_full_review(filepath)  [L25-32]`
  - `infer_genders(full_text, cache_key)  [L35-120]`
  - `save_gendered_review(full_text, author_gender, artist_name, artist_gender, original_filename)  [L123-141]`
  - `main()  [L144-182]`

### `review_scraper.py`

- Lines: 211; entry point: `if __name__ == "__main__"` guard
- Imports: bs4, json, os, random, re, requests, sys, time
- Module-level settings and state:
  - `HEADERS = {'User-Agent': 'Mozilla/5.0'}`
  - `BASE_URL = 'https://ra.co/reviews/'`
  - `SAMPLE_SIZE_PER_YEAR = 2000`
  - `PROGRESS_FILE = 'cache/scrape_cache.json'`
  - `OUTPUT_FOLDER = 'reviews'`
  - `SKIPPED_LOG = 'cache/skipped_reviews.txt'`
  - `SOFT_WARNINGS_LOG = 'cache/soft_warnings.txt'`
  - `ID_RANGES_BY_YEAR = {2002: (174, 776), 2003: (777, 1603), 2004: (1604, 2593), 2005: (2594, 3492), 2006: (3493, 4171), 2007: (41...`
- Functions:
  - `log_message(file_name, url, reason='')  [L32-34]`
  - `read_log(file_name)  [L36-39]`
  - `load_progress()  [L41-45]`
  - `save_progress(progress)  [L47-49]`
  - `extract_review_data(soup, url)  [L51-124]`
  - `save_review_file(data, url)  [L126-150]`
  - `scrape_review(url)  [L152-180]`
  - `main()  [L182-208]`

### `sample_analyser.py`

- Lines: 79; entry point: `if __name__ == "__main__"` guard
- Imports: openai, os, re, time
- Module-level settings and state:
  - `OPENAI_API_KEY = '<withheld: hard-coded credential>`
  - `client = OpenAI(api_key=OPENAI_API_KEY)`
  - `template = '\nYou are an expert music critic analyzing Resident Advisor electronic music reviews. Given the full text ...`
- Functions:
  - `get_score(review_text)  [L33-47]`
  - `process_reviews(folder)  [L57-76]`

### `sample_lemma_counter.py`

- Lines: 81; entry point: `if __name__ == "__main__"` guard
- Imports: glob, json, os, re, spacy
- Functions:
  - `load_lexicon(path)  [L12-24]`
  - `extract_review_text(path)  [L27-36]`
  - `main()  [L39-78]`

### `stat_tester.py`

- Lines: 605; entry point: `if __name__ == "__main__"` guard
- Imports: argparse, csv, dataclasses, json, logging, math, matplotlib, numpy, pandas, pathlib, re, scipy, statsmodels, sys, typing
- Module-level settings and state:
  - `plt = None`
  - `pd.options.mode.copy_on_write = True`
- Class `SpearmanResult` [L124–129]
- Class `ThresholdInfo` [L200–203]
- Functions:
  - `norm_id(raw)  [L32-37]`
  - `describe_series(s)  [L40-54]`
  - `cohens_d(x, y)  [L57-69]`
  - `hedges_g(x, y)  [L72-80]`
  - `clean_xy(x, y)  [L83-86]`
  - `simplify_gender(g)  [L89-101]`
  - `ensure_outdir(path)  [L104-105]`
  - `save_table(df, outdir, name)  [L108-116]`
  - `run_spearman(txt_dir, csv_path, outdir)  [L132-192]`
  - `load_core(csv_path, corpus_json)  [L206-237]`
  - `filter_valid_groups(df)  [L240-242]`
  - `descriptive_tables(df, outdir)  [L245-255]`
  - `effect_and_tests(df, outdir)  [L258-298]`
  - `anova_and_tukey(df, outdir)  [L301-321]`
  - `temporal_trends(df, outdir)  [L324-339]`
  - `regressions(df, outdir)  [L342-353]`
  - `distribution_tests(df, outdir)  [L356-374]`
  - `compute_threshold_and_or(df, txt_dir, outdir)  [L377-472]`
  - `maybe_plots(df, outdir, make_plots)  [L475-507]`
  - `run_part_a(args)  [L514-519]`
  - `run_part_b(args)  [L522-564]`
  - `build_parser()  [L567-579]`
  - `main(argv=None)  [L582-599]`

### `subject_noun_classifier.py`

- Lines: 80; entry point: none — statements run when the file is imported or executed
- Imports: json, openai
- Module-level settings and state:
  - `OPENAI_API_KEY = '<withheld: hard-coded credential>`
  - `client = OpenAI(api_key=OPENAI_API_KEY)`
  - `classification = {'strong': {}, 'medium': {}, 'weak': {}, 'weakest': {}}`
  - `system_prompt = 'You are a specialist in analyzing sentiment within Resident Advisor electronic-music reviews (2002–2024). ...`

### `tail_regression.py`

- Lines: 570; entry point: `if __name__ == "__main__"` guard
- Imports: __future__, argparse, dataclasses, json, math, numpy, pandas, pathlib, re, scipy, sys, typing
- Module-level settings and state:
  - `TEXTS_DIR = Path('gold_sampled_regression_texts')`
  - `CSV_PATH = Path('cache/ra_sentiment.csv')`
  - `SCORE_RE = re.compile('^\\s*Score:\\s*([-+]?\\d*\\.?\\d+)\\s*$')`
- Class `ObjConfig` [L248–254]
- Functions:
  - `reviewid_key(s)  [L52-52]`
  - `filename_key(s)  [L53-53]`
  - `read_score(p)  [L55-67]`
  - `load_joined()  [L69-94]`
  - `pcb_abs(a, c, mc, me)  [L97-102]`
  - `apply_pcb(s, c, mc, me)  [L104-105]`
  - `tail_asym_piecewise(u, c_tail, m_mid, m_pos, m_neg)  [L107-120]`
  - `fit_b_tied(y, u, a)  [L122-124]`
  - `_safe_corr(x, y)  [L127-129]`
  - `_lin_ccc(x, y)  [L131-136]`
  - `_explained_variance(y, yhat)  [L138-140]`
  - `_calibration(y, yhat)  [L142-149]`
  - `metrics_predictive(y, yhat)  [L151-174]`
  - `_make_pair_indices(n, n_pairs, seed)  [L177-179]`
  - `pairwise_dmse_magnitude(y, u, n_pairs, i1=None, i2=None, k=None)  [L181-194]`
  - `magnitude_metrics(y, u, k_for_spread=None)  [L196-206]`
  - `kfold_indices_stratified_by_abs_u(u, k, seed, n_bins=10)  [L209-229]`
  - `sign_tail_symmetry_penalty(u, qs=(0.9, 0.95, 0.99))  [L232-244]`
  - `logsq(x, target, lam)  [L256-259]`
  - `pack_params(c, mc, me, c_tail, m_mid, m_pos, m_neg, log_a)  [L261-262]`
  - `unpack_params(theta)  [L264-267]`
  - `cv_obj(theta, y, s_raw, splits, pairs, cfg, pcb_anchor=(0.71, 0.547, 1.0))  [L269-341]`
  - `main()  [L344-567]`
