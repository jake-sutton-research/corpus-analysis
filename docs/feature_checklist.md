# Feature Preservation Checklist — completed

Every item is present in the reorganised code. Unless a note says otherwise, it is covered by a test in `tests/` that compares the reorganised code (original-behaviour mode) with outputs captured from the original scripts. Notes in italics state where the evidence is weaker than a run-and-compare test.

Use: each line is ticked only when (a) the feature exists in the reorganised code, (b) its new location is recorded in the migration guide, and (c) the named check passes against the baseline captured from the original code. "Verify by" names the check type:

- **Exact** — outputs must be identical (text, integers, file schemas).
- **Numeric** — floating-point outputs equal within 1e-12 absolute tolerance, same order.
- **Source** — function body unchanged apart from imports/indentation, confirmed by comparing the parsed code.
- **Help** — command-line options, names and defaults identical.
- **Live-only** — needs a network or paid API call; preserved by Source check plus a recorded-response test, not by a live run.

## A. Data collection
- [x] A1 Per-year random sampling of RA review IDs from fixed ID ranges, 2,000 per year (Source)  — *code unchanged (byte-identical move + path constants); not run (live web)*
- [x] A2 Resumable scrape progress file (Exact)  — *code unchanged; not run*
- [x] A3 Review page parsing: title, date, author, keywords, URL, body (Exact on saved page fixtures)  — *code unchanged; no saved-page fixtures were built*
- [x] A4 Skip log and soft-warning log, same messages (Exact)  — *code unchanged; not run*
- [x] A5 Review file naming and header layout (Exact)  — *code unchanged; not run*

## B. Annotation
- [x] B1 GPT-4o gender/artist labelling prompt, model, temperature 0.4 (Source, Live-only)  — *offline replay*
- [x] B2 Parsing of the three-line bracketed answer, "Unknown" fallbacks, "error" result (Exact on recorded responses)
- [x] B3 Label cache keyed `file::title::author`, saved after every review (Exact)
- [x] B4 Missing-metadata handling (Exact)
- [x] B5 Writing labelled copies of reviews with three inserted header lines (Exact)
- [x] B6 GPT-4 0–10 favourability scoring prompt, model, temperature 0.0, score parsing, in-place header writing, 1-second pause (Source, Exact on recorded responses)
- [x] B7 Subject-noun classification prompt, four classes and weights, model, temperature 0.5 (Source, Live-only)  — *offline replay*

## C. Corpus preparation and linguistic analysis
- [x] C1 Corpus build from label cache: header split, HTML stripping, paragraph split, NLTK sentence split, keep only sentences ending in . ! ? (Exact on fixture reviews)
- [x] C2 Corpus cache reuse when present (Exact)
- [x] C3 Year × artist-group balancing by random down-sampling (Source; see finding M3 on seeding)  — *seeded run identical*
- [x] C4 spaCy pipeline `en_core_web_sm` with the same disabled components in each script (Source)
- [x] C5 Token filters: punctuation, spaces, numbers, named entities, proper nouns (Exact on fixtures)
- [x] C6 Lemmatisation and part-of-speech buckets: adjectives, adverbs, nouns, verbs (Exact)
- [x] C7 Subject-noun extraction (`nsubj`, `nsubjpass` nouns) (Exact)
- [x] C8 Example-sentence sampling: up to 5 reviews per group, one random sentence each (Source)  — *seeded run identical*
- [x] C9 Requirement that a lemma appears in both groups; sort by review count (Exact)
- [x] C10 Default VADER score lookup per word (Numeric)
- [x] C11 `corpus_mining.json` structure: five keys, `[word, count, score, examples]` (Exact)
- [x] C12 Coverage report: thresholds 1/5/10/20, unique and token coverage by part of speech, shared adjectives/adverbs, two histograms, lexicon-or-mining switch (Exact on text output)
- [x] C13 Sample lexicon coverage counter (Exact)
- [x] C14 Metadata processing: ID pattern parsing, date and title from key, gender simplification map (Exact)
- [x] C15 Temporal handling: year from date, tercile periods early/mid/recent (Exact)

## D. Lexicon
- [x] D1 Flattening of mined data, 10 padded examples, part-of-speech map (Exact)
- [x] D2 System prompt, user prompt layout, model `gpt-4o`, temperature 0.4 (Source)  — *offline replay*
- [x] D3 Retry with exponential wait, 3 attempts, skip on failure (Source)  — *offline replay (one retry exercised)*
- [x] D4 Resume by completed tokens; save every 10 items (Exact)
- [x] D5 Row schema: token, pos, default_score, new_score, action, rationale, confidence, ambivalent, modifier_effect (Exact)
- [x] D6 VADER-format text lexicon output with optional modifier column (Exact)
- [x] D7 Lexicon checker: five flag rules and messages, file rewritten (Exact)
- [x] D8 Modifier restoration: normalisation, update rule, added-row defaults (Exact)
- [x] D9 Lexicon loading: `lemma_pos` keys, modifier separation, ±4 clipping, zero/null skipping (Numeric)
- [x] D10 Subject-noun weight loading (Numeric)

## E. Sentiment analyser
- [x] E1 Standard VADER scores (baseline path) (Numeric)
- [x] E2 Custom lexicon substitution and `lemma_pos` lookup (Numeric)
- [x] E3 Positive/negative token scaling and offsets with clipping (Numeric)
- [x] E4 Intensifier and attenuator handling, booster re-keying through spaCy (Numeric)
- [x] E5 Negation: list extension, `n't` splitting, `N_SCALAR` (Numeric)
- [x] E6 Raw-form word set (Exact)
- [x] E7 Possessive `'s` skipping (Exact)
- [x] E8 Quotation scanner: all ten pairs and every guard (Exact on a fixture set covering each inner helper)
- [x] E9 Quotation typing: title, word, short, passage, unknown; title-case ratio rule (Exact)
- [x] E10 Quote-region weighting and neutral-mass adjustment (Numeric)
- [x] E11 Title-quote sentence boost (Numeric)
- [x] E12 Artist/title name-mention boost (Numeric)
- [x] E13 Subject-noun boost by dependency role (Numeric)
- [x] E14 Compound formula with alpha, negative weight, neutral weight, bias (Numeric)
- [x] E15 Sentence-position multipliers and normalisation (Numeric)
- [x] E16 Paragraph detection, paragraph-position multipliers, first/last non-neutral rule (Numeric)
- [x] E17 Sentence → paragraph → document aggregation and `eval_sents` count (Numeric)
- [x] E18 Fixed Fisher weighting step (k=0.30, m=13.5, a=2.425) (Numeric)
- [x] E19 Fixed magnitude correction step (p=0.66, a=0.66, β=0) (Numeric)
- [x] E20 Fixed three-segment cubic scale calibration, all 12 coefficients (Numeric)
- [x] E21 All 25 parameter defaults and the sign rules applied on load (Exact)
- [x] E22 Parameter file creation when missing, merge when present (Exact)  — *creation of a missing parameter file not exercised by a test; code unchanged*
- [x] E23 Corpus scoring: 2025 skip, name tokens of 3+ characters, 12 CSV columns in order (Exact / Numeric)
- [x] E24 Scores for all 300 sample texts under the committed parameter file (Numeric)
- [x] E25 Rhetorical-structure behaviour as coded (E15–E17 together) (Numeric)

## F. Evaluation against the scored sample
- [x] F1 Sample loading and score rescaling `(score / 5) − 1` (Numeric)
- [x] F2 `quick_eval_main`: Spearman, Kendall tau-b, Pearson, RMSE, MAE, R², document and sentence saturation, tie rate, sign recalls, scatter plot (Numeric on printed values)
- [x] F3 `baseline_vader_eval_main`: same statistics for standard VADER (Numeric)
- [x] F4 `plot_pred_vs_gold` (figure elements compared)
- [x] F5 Runner Part A: ID normalisation, score parsing, Spearman, unmatched-key lists (Exact / Numeric)

## G. Calibration, weighting and regression experiments
- [x] G1 `tune()`: every argument and default, search space, objectives, both samplers, fold construction, variance penalty, ensemble, final write to parameter file (Source, Help; fixed-seed single-objective run Numeric)
- [x] G2 The call at the bottom of `review_analyser.py` with its 17 chosen argument values (Exact)  — *run block moved unchanged; the 200-trial run itself was not executed*
- [x] G3 `calibration()` monotone calibrator and its parameter grid search (Source; see finding B6)  — *text unchanged; raises NameError as in the original*
- [x] G4 Commented-out Fisher affine fit block kept as is (Exact)  — *kept as a string block after calibration()*
- [x] G5 Fisher weighting script: transform, grid, objective weights, all 17 options (Help, Numeric with default options)
- [x] G6 Magnitude regression: three transforms, grid, seven objective weights, 24 options (Help, Numeric)
- [x] G7 Error regression: ten warp families, grids incl. dense and widened modes, penalties, 23 options, exports (Help, Numeric)
- [x] G8 Tail regression: joint objective, symmetry penalty, legacy comparison values, 32 options, exports (Help, Numeric)
- [x] G9 Bias-family comparison script: six families, coarse/fine/CV grids, comparison rules, bootstraps, split, repeated folds, benchmark, all switches (Source, Numeric)
- [x] G10 `final_calibration.py` function text and all constants (Exact text)
- [x] G11 Each differing copy of shared helpers kept with its own behaviour: `load_joined` ×4, `kfold_indices` ×3, `pairwise_dmse_magnitude` ×3, `read_score` ×2, `signed_power` ×2, `balanced_sign_recall` ×2, `_make_pair_indices` ×2, `_lin_ccc` ×2, `_explained_variance` ×2, `metrics_predictive` ×2 (Source)
- [x] G12 Regression sampling: token influence, uncertainty, rare-token count, 36 strata, weights 0.5/0.3/0.2, seed 42, N=300, token cache, text export (Numeric; selected IDs Exact)  — *original sampler run twice (deterministic); reorganised sampler selects the same 300 files (see test_report.md)*

## H. Group statistics and figures
- [x] H1 Data loading, author clean-up, text attachment with fallback key, four group cells (Exact)
- [x] H2 Descriptive table (Numeric)
- [x] H3 Welch t, Mann–Whitney U, Cohen's d, Hedges' g for four pairs × three metrics (Numeric)
- [x] H4 Hand-written Benjamini–Hochberg adjustment (Numeric)
- [x] H5 Two-way ANOVA type II and Tukey HSD, incl. fallback parsing path (Numeric)
- [x] H6 Temporal trends: Spearman and linear fit on yearly means (Numeric)
- [x] H7 Two OLS models with HC3 errors (Numeric)
- [x] H8 KS and Levene tests (Numeric)
- [x] H9 Favourability threshold from stratum medians, fallbacks 0.15 and 0.12, proportions, odds ratios with +0.5 correction (Numeric)
- [x] H10 Wilson interval, log odds-ratio interval, bootstrap interval, ECDF helpers (Numeric)
- [x] H11 Part B optional histograms and yearly-mean plots (file names Exact)  — *file names identical; image content not compared*
- [x] H12 Part C steps 1–20, each with its file name, axis limits, palette, rolling window 3, grey-out threshold 20, bootstrap seed 42 (file list Exact; underlying numbers Numeric)  — *file names identical and underlying tables identical; image content not compared*
- [x] H13 Table writer: CSV + Markdown pair for every table (Exact)
- [x] H14 Runner options and defaults (Help)
- [x] H15 `stat_tester.py` kept whole with its own labels, options and defaults (Help, Numeric)

## I. Data and results
- [x] I1 All 20,053 review files present, byte-identical (checksum list)
- [x] I2 All 300 scored sample files present, byte-identical
- [x] I3 All 15 cache files present, byte-identical
- [x] I4 All 46 committed result files present, byte-identical, kept apart from new runs
- [x] I5 Every path used by every script resolves to the same file as before

## J. Configuration and access
- [x] J1 OpenAI calls work with the key read from the environment; no key in any file
- [x] J2 Every setting listed in the inventory has the same value after centralising  — *25 parameters and other constants compared*
