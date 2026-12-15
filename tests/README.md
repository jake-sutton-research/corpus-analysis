# Tests

| File | What it shows |
|---|---|
| `test_preservation_analyser.py` | standard VADER, custom VADER, negation, intensifiers, quotations, lexicon look-ups, sentence scores, aggregation, feature extraction, parameters, relation to the committed score file |
| `test_preservation_tuning.py` | per-parameter sensitivity; fixed-seed tuning run |
| `test_preservation_evaluation.py` | `quick_eval` and baseline reports; `calibration()` as committed |
| `test_preservation_statistics.py` | Parts A–C tables, report and file set; committed Part B tables; `stat_tester`; closed-form checks of effect sizes and intervals |
| `test_preservation_cli_and_scripts.py` | command-line options; OpenAI-backed scripts offline; lexicon scripts; data checksums; corpus mining and coverage (slow) |
| `test_preservation_experiments.py` | the five calibration / regression experiments with default options (slow) |
| `test_fixes.py` | behaviour of the corrections F1–F21 |

`baselines/original/` holds outputs captured from the original, unmodified scripts (commit `fe9954de`) and must not
be regenerated from this code. `harness/capture_all.sh <python> <repository> <output folder>` is the script that
captured them; it can be pointed at a checkout of the original repository to capture them again.

`harness/fake_openai/` is a local stand-in for the `openai` package, used only by the offline replay test.
Preservation tests set `CORPUS_ANALYSIS_LEGACY=1`; tests never write into `data/` (they work in a temporary copy).
