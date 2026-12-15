# Data

All files here are the original project's files, byte-identical, at new locations (`docs/migration_guide.md`, section 3).

| Folder | Content |
|---|---|
| `raw/reviews/` | 20,053 scraped RA reviews (third-party copyrighted text) |
| `processed/` | cleaned corpus, mined vocabulary, sentiment scores, sample table, the 300 human-scored reviews |
| `lexicon/` | custom lexicon (JSON and VADER text format), subject-noun weights |
| `config/` | analyser parameters (`globals.json`; `globals_optimised.json` is an identical copy used by no script) |
| `cache/` | label cache (model-inferred gender labels of named people: sensitive), scrape progress and logs, token cache |
| `samples/` | empty; reserved for a small shareable sample |

`processed/aggregate_cache.json` is read or written by no script and is kept for review.
Scripts overwrite these files when run; keep a copy if you need the stored state.
