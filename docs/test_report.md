# Test Report

Run on 15 December 2026 on the final state of this repository, Python 3.13.18, package versions as pinned in
`pyproject.toml` (full list: `tests/baselines/original/environment_freeze.txt`).

```text
pytest                 63 tests: 62 passed in 21 min 9 s in one run; the 63rd (F21, added afterwards)
                       passed in a separate run together with the statistics and corrections tests
pytest -m "not slow"   not re-timed after the last additions (52 passed in 3 min 22 s before them)
```

## What the preservation tests compare (original-behaviour mode against the original scripts)

| Area | Evidence | Result |
|---|---|---|
| Data and committed results | SHA-256 of 20,414 files | all identical at new locations |
| Standard VADER | scores for 300 reviews + 33 hand-written inputs | identical |
| Custom VADER, sentence level | pos / neg / neu / compound, token count and weight for every sentence of the 300 reviews | identical (difference 0) |
| Custom VADER, review level | compound, pos, neg, neu, eval_sents; two name-token styles | identical |
| Negation, intensifiers, quotations | hand-written inputs, with and without name tokens | identical |
| Quotation scanner | spans for 300 reviews + fixtures | identical |
| Feature extraction | token, lemma, tag, dependency for 300 reviews | identical |
| Lexicon and subject-noun loading, analyser state | full contents | identical |
| Parameters and defaults | 25 + 25 values | identical |
| Parameter sensitivity | 26 names × 25 reviews | identical |
| Tuning | fixed-seed 6-trial run: best parameters, CV metrics, printed report, written parameter file | identical |
| Evaluation reports | `quick_eval`, baseline (two call orders) | byte-identical text |
| Corpus scores | 502 reviews against the committed file | identical; relation to committed compound holds to 1e-12 |
| Parts A–C | printed report, 11 Part B tables (CSV + Markdown), Part A lists, file set incl. 34 figures | identical; committed Part B tables reproduced to 1e-9 |
| `stat_tester` | printed report, tables, file set | identical |
| Experiments (5 scripts, default options) | complete printed output | byte-identical (one timing line excluded) |
| Command-line options | `--help` of 6 scripts | byte-identical |
| OpenAI-backed scripts (4) | offline replay: 49 requests, printed output, 6 kinds of written file | identical |
| Lexicon checker, modifier restore, sample counter, coverage report | printed output, file bytes | identical |
| Corpus mining | seeded run: printed output, SHA-256 of the 20 MB output | identical |
| Regression sampler | selected 300 files and their contents (run by hand, not in the suite) | identical |

## Not verified by running

- Scraper (live web) — code is the original file with four path constants changed.
- The four OpenAI-backed scripts against the real service — verified offline only.
- The 200-trial multi-objective tuning run — not repeatable even in the original (unseeded sampler).
- `calibration()` — raises `NameError` in the original and here.
- Figure contents — the same files are written and the tables behind them are identical; images were not compared.
- Corrected behaviour on pandas 3.
- Whether the committed Part C figures match — they come from an earlier version of the runner (finding B26).
