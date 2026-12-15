# Findings: Security, Bugs and Methodological Concerns

Version 2 (after running the code). The first version was written from reading only; every item below has now been
checked by running the original scripts, and its status is given in section 0. Items are described as they exist in
the ORIGINAL code. Corrections are described in `fixes.md`; the original behaviour remains available with
`CORPUS_ANALYSIS_LEGACY=1`.

## 0. Status of every finding

| Finding | Confirmed by running | Status |
|---|---|---|
| S1 hard-coded OpenAI key | yes (one key, four files, public repository) | removed from the files; **still in Git history — revoke it** |
| B1 title-case threshold ignored | yes | corrected (F2) |
| B2 duplicated key in defaults table | yes | corrected (F5) |
| B3 `C_INCR` forced negative | yes (no effect at stored value 0) | corrected (F4) |
| B4 name-mention boost differs between evaluation and scoring | yes: 259 of 300 reviews score differently | corrected (F3) |
| B5 `final_calibration.py` syntax error | yes | corrected (F6) |
| B6 `calibration()` undefined inputs | yes: `NameError: name 'compounds' is not defined` | corrected (F19): inputs supplied; original text kept |
| B7 `stat_tester.py` default fails | yes | corrected (F7) |
| B8 folder names do not line up | yes | labeller/miner corrected (F8); sampled/gold left |
| B9 running `review_analyser.py` tunes instead of scoring | yes | kept; scoring entry point added |
| B10 import side effects | yes | kept |
| B11 `lexicon_checker.py` rewrites the same file unchanged | yes (file bytes unchanged, 12 flags printed) | kept |
| B12 builder resumes by token only | by reading and offline replay | corrected (F9) |
| B13 wrong count in scorer message | yes | corrected (F10) |
| B14 unused variables | by reading | kept |
| B15 custom analyser alters standard VADER for later users | yes: baseline report differs by call order | corrected for the baseline (F12) |
| B16 `plot_eval_sents_vs_human_scores.py` draws no plots | yes | file renamed `eval_sents_bias_families.py`; old name still runs |
| B17 committed results incomplete relative to code | yes, see B26 | recorded |
| B18 two definitions of "favourable" | yes | corrected (F21), owner chose the calculated cut-off |
| B19–B26, E1 (new, section 3b) | yes | see each item |
| B27 tuner and evaluation never matched reviews to their names | yes: 0 of 300 matched | corrected (F17) |
| B28 separator line scored as review text | yes | corrected (F18) |
| M3 unseeded sampling | yes | optional seed added (F20); default unchanged |

## 1. Security — action needed now

**S1. A live-format OpenAI secret key is committed in four files of a public repository.**
Files: `lexicon_builder.py` (line 17), `review_labeller.py` (line 11), `sample_analyser.py` (line 7), `subject_noun_classifier.py` (line 8). It is the same key in all four, introduced in commit `fe9954de`. The repository could be read and cloned without signing in, so the key must be treated as compromised.

1. Revoke the key in your OpenAI account today, before anything else. Removing it from the files does not make it safe.
2. Check the OpenAI usage page for charges you do not recognise.
3. The four scripts now read `OPENAI_API_KEY` from the environment or `.env`; `.env.example` holds a placeholder only. An offline replay shows the requests they send are unchanged.
4. The key remains in the Git history after it is removed from the files. Cleaning history means rewriting the two commits and force-pushing; this has not been done and happens only with your approval. Once the key is revoked the history copy is harmless, so the rewrite is optional.

The key is not reproduced in any document produced by this audit.

**S2. No other credentials found.** The scraper sends only a generic browser header.

## 2. Data, rights and privacy — for your decision

**D1. Full text of 20,053 Resident Advisor reviews is published in the repository** (`reviews/`), and again inside `cache/corpus_cache.json`, `cache/aggregate_cache.json`, `cache/impact_stratified_sample.csv` and the 300 sample files. This is third-party copyrighted text in a public repository. It has been kept in full at your instruction (`data/raw/reviews/`).

**D2. `cache/label_cache.json` holds machine-inferred gender labels for named authors and artists** (about 20,000 entries, including "Cisgender Man" and "FLINTA" assigned to named people by GPT-4o). Inferred gender of identifiable people is sensitive personal data in many jurisdictions. Same decision as D1.

**D3. Repository size.** 341 MB, including a 71 MB pickle (`tokens_cache.pkl`) that can be regenerated and a 40 MB file no script uses.

## 3. Bugs and inconsistencies found in the original code

**B1. The tuned title-case threshold is never used.** The analyser reads `TITLECASE_RATIO_THRESHOLD`. The parameter file and `tune()` use `QUOTE_TITLECASE_RATIO_THRESHOLD`. The stored value 0.3 is therefore ignored and the built-in 0.6 applies; during tuning, changing this value has no effect on scores.

**B2. Default table for the parameter file has a duplicated key.** In `_load_globals`, `LAST_SENT_PARAGRAPH_MULT` appears twice, the first time carrying the last-paragraph default (1.5). `LAST_PARAGRAPH_MULT` is therefore missing from a newly created parameter file. Scores are unaffected because the value falls back to its default elsewhere, but a freshly written file is incomplete.

**B3. `C_INCR` is forced negative.** The loader applies `-abs(...)` to the capitalisation increment, which is positive (0.733) in standard VADER. The stored value is 0.0, so this currently has no effect; with any non-zero value capitalised words would be dampened rather than emphasised.

**B4. Name-mention boost behaves differently in evaluation and in corpus scoring.** `main()` builds name tokens in original case; `quick_eval_main()` lower-cases them; `score_sentence` compares against the token's original text. In evaluation and tuning a capitalised artist name therefore does not match, so the boost is applied in corpus scoring but mostly not in the runs that tuned and validated the parameters.

**B5. `final_calibration.py` cannot be imported or run.** The function is indented under nothing (syntax error at line 3) and nothing in the repository calls it. It looks like a method cut from a class.

**B6. `calibration()` in `review_analyser.py` uses `compounds` and `gold_scores` that are not defined inside it.** It can only work if those names exist at module level, which they do not. It appears not to be runnable as committed.

**B7. `stat_tester.py` fails with its default options.** The default is `--run C`, but the file has no Part C function, so the default run ends in a `NameError`. Parts A and B work when requested.

**B8. Folder names do not line up.**
- `review_labeller.py` writes to `gendered_reviews/`; `corpus_miner.py` reads from `cache/gendered_reviews/`. Neither folder is in the repository. The miner only works today because `cache/corpus_cache.json` already exists.
- `regression_sampler.py`, `sample_analyser.py` and `sample_lemma_counter.py` use `sampled_regression_texts/`; everything downstream uses `gold_sampled_regression_texts/`. The step that turns one into the other is not in the code.

**B9. Running `review_analyser.py` does not score the corpus.** It runs a 200-trial tuning job, overwrites `cache/globals.json`, then runs the evaluation. `main()`, which produces `cache/ra_sentiment.csv`, is never called.

**B10. Importing `review_analyser.py` has side effects.** It creates the `cache/` folder and writes `globals.json` if missing.

**B11. `lexicon_checker.py` reads and writes the same file** although its variables are named "backup" and "output"; all its removal lines are commented out, so it only prints flags and rewrites the file.

**B12. The lexicon builder resumes by token text only.** A word mined under two parts of speech (for example as noun and verb) is skipped the second time on a resumed run. Four lexicon rows carry the text `"null"` as modifier type rather than an empty value.

**B13. `main()` reports the full corpus size as the number written** even though 2025 reviews are skipped.

**B14. An unused variable** `passage_detected` is set in `score_sentence` and never read; the unused `pos` argument of `prepare_output` in the miner.

**B15. The analyser changes settings inside the `vaderSentiment` package itself** (negation list, booster list, increments). Any standard VADER object created later in the same session, including in `baseline_vader_eval_main`, may be affected. Confirmed: the baseline report differs depending on call order.

**B16. `plot_eval_sents_vs_human_scores.py` draws no plots.** Its name no longer matches its content.

**B17. Committed results are incomplete relative to the code.** Part C figures 13, 14, 16, 18 and 20 are absent, the mixed-effects step recorded a failure ("singular covariance structure"), and Part A saves only its unmatched-key lists (the correlation itself is printed, not saved). `Figure_1.png` and `Figure_2.png` are not produced by any script.

**B18. Part B and Part C define "favourable" differently.** Part B computes its threshold from the scored sample (0.113694 in the committed output) and counts scores strictly above it. Part C (steps 6 and 20, and the reference lines in steps 9 and 10) uses a fixed constant, 0.1137, and counts scores equal to or above it. The fixed constant does not update if the computed threshold changes.

## 3b. Findings added by running the code

**B19. The committed `ra_sentiment.csv` was produced before the last calibration step existed.** For all 502 sampled reviews, pos, neg, neu and eval_sents recomputed by the current code equal the committed values exactly, while compound differs (mean absolute difference 0.074). Applying the three-segment cubic scale calibration to the committed compound reproduces the recomputed compound to 2.5e-16 on all 502. So the stored scores, and every committed table and figure built on them, correspond to the code without that step. The favourability threshold (0.1137) and Part A correlation (Spearman 0.4077) belong to that earlier state. Not changed.

**B20. Negation, intensifiers and attenuators were inert.** See `fixes.md`, F1. Corrected, switchable.

**B21. `regression_sampler.py` never wrote `impact_stratified_sample.csv`** although it printed that it had. Corrected (F11).

**B22. `tokens_cache.pkl` does not match the score file.** It holds 20,053 token lists; `ra_sentiment.csv` has 20,052 rows. The sampler treats this as a mismatch, deletes the cache and re-tokenises the corpus on every first run. Data left as is.

**B23. The 300 scored reviews cannot be regenerated from the repository.** The committed `impact_stratified_sample.csv` shares 98 of its 300 reviews with `gold_sampled_regression_texts/`; running the sampler today on the committed score file selects 300 reviews of which 40 are in that folder. The scored set therefore came from an earlier state of the scores. It also has the column `num_sents` where the current score file has `eval_sents`. Recorded.

**B24. `tune()` ties `B_INCR` to `B_DECR`** (`suggest_float("B_INCR", B_DECR, B_DECR)`), so it writes a negative `B_INCR` to the parameter file; the loader takes the absolute value. Harmless while intensifiers were inert; handled in F1.

**B25. Three Part C figures were written as `….png.png`.** Corrected (F16).

**B26. The committed Part C output is from an earlier version of the runner.** The current code writes figures 13, 14, 16, 18 and 20, which are absent from `results/original_run/`; step 12 fails in the same way in both ("Cannot predict random effects from singular covariance structure"). Recorded.

**B27. `tune()` and `quick_eval` never matched a scored review to its corpus entry.** Corpus ids begin `<date>_<slug>.txt`; the lookup used the name without `.txt`. The tuner therefore tuned without the artist/title boost, and the evaluation fell back to names parsed from the file name. Corrected (F17).

**B28. The dashes line in the human-scored files was scored as text** by tuning, evaluation and baseline. With B4, B27 and B28, 147 of 300 reviews scored differently in evaluation than in corpus scoring. Corrected (F18).

**B29. Re-tuning does not demonstrably improve agreement with the human scores**, with or without the corrections (`retune_report.md`). The corpus was not re-scored.

**E1. Part C requires pandas 2.** On pandas 3.1 step 6 raised `TypeError` (int of a Series). All other outputs were identical on pandas 2.2 and 3.1. `pyproject.toml` pins pandas 2.2.3; the failing line is also corrected (F13).

**E2. `quick_eval` and `baseline_vader` measure agreement on the scale [-1, 1]**, converting human scores with `score / 5 − 1`. R² is negative for both (−1.00 custom, −6.24 standard VADER): the scores rank reviews moderately well but are not calibrated to the human scale in absolute terms. Recorded.

## 4. Methodological notes (recommendations only)

**M1. Origin of the 300 scores.** The owner confirms they were assigned by human annotators, not by the GPT-4 scorer in the repository (`annotation/sample_scorer.py`, labelled as an alternative approach). The number of annotators, the instructions they were given and any agreement measure are not recorded in the repository and should be added to the README.

**M2. Parameters, calibration and thresholds are all fitted on the same 300 reviews** that are then used to report agreement (Part A) and to set the favourability threshold (Part B). There is no held-out set, so reported agreement is optimistic. The scripts use cross-validation internally, but the final fixed constants in `score_review` were chosen on the full sample.

**M3. Several steps cannot be reproduced exactly.** `corpus_miner.py` and `review_scraper.py` use unseeded random sampling; the multi-objective tuning sampler is created with no seed even though a seed argument is passed; all GPT steps run at temperature above zero except sample scoring. Reruns will give different corpora, lexicons and parameters.

**M4. The sample was chosen using the model's own scores** (sentiment bands and uncertainty come from `compound`), and then used to calibrate that model. This is a form of selection on the outcome and should be stated.

**M5. Labels and lexicon come from a language model without recorded validation.** No agreement check against human labels is present for gender labels, lexicon scores or subject-noun classes. 2,625 authors and about 2,400 artists are labelled "Unknown"; a further 2,449 artists are "Mixed Group". These are dropped from the four-cell analysis.

**M6. Group sizes are very unequal** (authors: about 15,000 cis-male vs 1,800 FLINTA). The tests used (Welch, Mann–Whitney) tolerate this, but reviews by the same author are treated as independent in all Part B tests; the mixed-effects model that would address this is the step that failed.

**M7. Multiple-comparison correction is applied within each metric and test (four p-values at a time)**, not across the whole family of tests, and adjusted values are not capped at 1.

**M8. Tercile periods are computed on the data at hand**, so period boundaries differ between the sampler and the runner if the row sets differ.

**M9. Stacked fixed corrections.** `score_review` applies three corrections in sequence, each fitted separately on the same sample, on top of tuned parameters. The four regression scripts explore alternatives whose chosen outputs are copied into code by hand; there is no recorded link from a script run to the constants in use.

**M10. Version sensitivity.** Lemmas and tags come from `en_core_web_sm`, and lexicon keys depend on them. A different spaCy or model version changes lookups and therefore scores. The versions used for the committed results are not recorded.
