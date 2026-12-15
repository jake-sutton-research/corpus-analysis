# Stage Reports

Reference ("baseline") = outputs captured by running the original, unmodified scripts at commit `fe9954de`
in the pinned environment (`tests/baselines/original/environment_freeze.txt`).

## Deviations from the approved plan

1. **Order.** The 18 whole-file moves were done before credentials and data relocation, so that each step could be
   verified on its own without temporary import scaffolding.
2. **No Git branch or stage commits could be delivered.** The working environment does not permit branch creation,
   and refuses commits containing files above 10 MB (four of the original data files). The work was checkpointed
   locally stage by stage, but it is handed over as one archive. `migration_guide.md` section 5 shows how to put it
   on a branch. `main` and the Git history of your repository were not touched.
3. **Stage 7 (readability) is partial.** Done: module docstrings for every moved or new module, status labels,
   central paths, credential helper. Not done: type hints, logging, reformatting, renaming.
4. **Stage 8 (merging identical helpers) was not done.** On inspection, several structurally identical helpers call
   helpers that differ between files (for example `magnitude_metrics` is identical in four scripts but calls
   `pairwise_dmse_magnitude`, which has three versions). Merging needs a per-function dependency check; it was left
   so that no experiment silently changes. All copies remain in place.
5. **Corrections (F1–F16) were added** at the owner's request after Stage 6 (`fixes.md`).

## Stage 0 — Baseline capture (no repository change)

Captured: analyser outputs at sentence and review level for the 300 scored reviews and 33 hand-written inputs;
quotation spans; tokens, lemmas, tags and dependencies; standard VADER; loaded lexicon and analyser state;
per-parameter sensitivity; fixed-seed tuning run; `quick_eval` and baseline reports; Parts A–C tables, printed
report and file list; `stat_tester`; default-option runs of the five experiment scripts; `--help` of six scripts;
lexicon checker, modifier restore, coverage and counter outputs; seeded corpus mining; an offline replay of the four
OpenAI-backed scripts; SHA-256 of all 20,414 data and result files.

Findings confirmed or added by running (details in `findings.md`):
- The environment reproduces the original: pos / neg / neu / eval_sents equal the committed score file exactly on
  all 502 sampled reviews; the 11 committed Part B tables are reproduced to 1.4e-12.
- The committed `ra_sentiment.csv` predates the final scale-calibration step (B19).
- Negation and intensifiers were inert (B20). Title-case threshold ignored (B1). Name-case mismatch affects 259 of
  300 reviews (B4). Baseline depends on call order (B15). `calibration()` raises `NameError` (B6).
  `stat_tester.py` default fails (B7). Part C needs pandas 2 (E1).
- Reruns of the experiment scripts and of the seeded tuning run are deterministic.

## Stage 1 — Scaffolding
Added: `pyproject.toml` (pinned versions), `.gitignore`, `.env.example`, package folders. Changed: nothing.

## Stage 4a — Whole-file moves
Moved: 18 scripts (table in `migration_guide.md`), byte-identical (SHA-256 checked). Added: 17 root entry points with
the original names. Preserved: everything; no content change.

## Stage 2 — Credentials
Changed: the hard-coded key line in four scripts now reads `OPENAI_API_KEY` from the environment or `.env`.
Verified: offline replay — identical requests (model, temperature, prompts), printed output and written files.
**The key is still in the Git history of the original repository and must be revoked.**

## Stage 3 — Data relocation and central paths
Moved: all data and committed results (20,414 files, byte-identical). Added: `paths.py`. Changed: 58 path literals
in 19 files. Verified: full capture identical to the reference (13 JSON, 46 text, 20 CSV files, 42 figures present;
largest numeric difference 0).

## Stage 5 — Split of `ra_analysis_runner.py`
Into `stats_helpers`, `part_a_spearman`, `part_b_group_analysis`, `part_c_figures`, `runner`.
All 37 functions and classes structurally identical to the original. Verified: printed report byte-identical,
all tables identical, same figure files.

## Stage 6 — Split of `review_analyser.py`
Into `settings`, `loaders`, `quotes`, `custom_vader`, `score_corpus`, `pred_vs_gold`, `quick_eval`,
`baseline_vader`, `monotone_calibrator`, `tuning`. 12 of 13 functions and classes structurally identical; `tune()`
differs only in the five places where it reaches the analyser's parameters (U3).
Verified: full capture identical to the reference (largest numeric difference 0); fixed-seed tuning run identical
(trials, best parameters, metrics, printed report, written parameter file); per-parameter sensitivity identical.

## U4 — Run-on-import scripts
`corpus_miner.py`, `lexicon_checker.py`, `subject_noun_classifier.py`: statements wrapped in `main()`, structurally
identical. Verified: seeded mining output byte-identical; checker output identical; offline replay identical.

## Corrections F1–F21
See `fixes.md`. Verified: with `CORPUS_ANALYSIS_LEGACY=1` every preservation test still passes.

## Final verification
See `test_report.md`.
