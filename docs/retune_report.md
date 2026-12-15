# Re-tuning with the Corrections On: Comparison with the 300 Human Scores

15 December 2026. Requested by the repository owner: re-tune with the corrections enabled, compare against the
300 human scores, re-score the corpus only if the comparison supports it.

## Outcome

**The comparison does not support a re-score. The corpus was not re-scored**, and `data/config/globals.json`,
`data/processed/ra_sentiment.csv` and `results/original_run/` are unchanged. The owner confirmed on the same day
that scoring the whole corpus is not needed at this stage.

## Decision rule (written before the runs; `results/retune_2026-12-15/decision_rule.md`)

- Reference: original behaviour with the committed parameter file, on all 300 reviews. Its parameters were fitted
  on these same 300, which favours the reference.
- Candidate: all corrections on, parameters chosen by the repository's own `tune()` with its run-block settings.
  Search ranges as written in `tune()` (primary) and widened (secondary).
- Evidence: scores for reviews the tuner did not see (5 folds: tune on four, score the fifth), three tuning seeds,
  scores averaged over the seeds.
- Re-score only if Kendall tau-b **and** Spearman are above the reference, the 95% interval for the Kendall
  difference (paired bootstrap, 10,000 resamples of reviews) excludes 0, **and** RMSE is not worse.

## Result

72 tuning runs (2 behaviours × 2 search ranges × 3 seeds × 5 folds + one run on all 300), 200 trials each for the
repository ranges and 300 for the wide ranges. All completed.

| Scoring, on the 300 human-scored reviews | Spearman | Kendall | Pearson | RMSE | MAE | Neg. recall | Pos. recall |
|---|---|---|---|---|---|---|---|
| Reference: original behaviour, committed parameters | 0.4001 | 0.2928 | 0.4083 | 0.3701 | 0.3020 | 0.778 | 0.708 |
| Scores stored in `ra_sentiment.csv` | 0.4077 | 0.2981 | 0.4070 | 0.3637 | 0.3126 | 0.722 | 0.708 |
| Corrections on, committed parameters (no re-tune) | 0.3923 | 0.2879 | 0.4035 | 0.3702 | 0.3001 | 0.667 | 0.717 |
| **Corrections on, re-tuned, repository ranges (unseen reviews)** | 0.4108 | 0.3007 | 0.4343 | 0.3099 | 0.2500 | 0.556 | 0.842 |
| Corrections on, re-tuned, wide ranges (unseen reviews) | 0.4192 | 0.3071 | 0.4476 | 0.3075 | 0.2510 | 0.556 | 0.838 |
| Control: original behaviour, re-tuned, repository ranges (unseen) | 0.4175 | 0.3030 | 0.4436 | 0.3092 | 0.2526 | 0.556 | 0.838 |
| Control: original behaviour, re-tuned, wide ranges (unseen) | 0.3985 | 0.2907 | 0.4096 | 0.3414 | 0.2752 | 0.611 | 0.796 |

Differences from the reference, with 95% intervals:

| Candidate − reference | Kendall | Spearman | RMSE (negative = better) |
|---|---|---|---|
| Corrections on, repository ranges | +0.008 [−0.034, +0.047] | +0.011 [−0.043, +0.060] | −0.060 [−0.077, −0.042] |
| Corrections on, wide ranges | +0.014 [−0.026, +0.054] | +0.019 [−0.033, +0.069] | −0.063 [−0.079, −0.046] |
| Corrections on − original behaviour, both re-tuned, repository ranges | −0.002 [−0.033, +0.027] | −0.007 [−0.045, +0.031] | +0.001 [−0.012, +0.013] |

## Reading

1. **Rule not met.** Kendall and Spearman are slightly above the reference and RMSE is clearly lower, but the
   interval for the Kendall difference includes 0 for both search ranges. The ranking of reviews is not
   demonstrably better.
2. **The corrections themselves make no measurable difference to agreement.** Re-tuning the original behaviour in
   the same way gives the same result as re-tuning with the corrections on (last row of the second table).
3. **The lower RMSE comes from re-tuning, not from the corrections**, and part of it from averaging three sets of
   scores. Single seeds give 0.29–0.34 against 0.37.
4. **Negative reviews are recognised less often after re-tuning** (10 of 18 against 14 of 18), positive ones more
   often (0.84 against 0.71). The 18 clearly negative reviews are too few to settle this, but it argues against
   replacing the scores for an analysis that compares favourable and unfavourable reviews.
5. **Tuning is unstable.** The three seeds choose visibly different parameters (for example negation strength
   −0.5, −0.1 and −1.7) and their agreement on unseen reviews ranges from 0.39 to 0.43. 300 reviews do not pin
   the parameters down.
6. In-sample figures (tuned and measured on the same 300, 0.38–0.46) are in `report.txt` and are not evidence.

## Defects found while preparing the comparison (corrected, switchable)

- **F17.** `tune()` and `quick_eval` looked reviews up by an id without `.txt`, so the lookup never matched: the
  tuner used no artist/title names at all and the evaluation took them from the file name.
- **F18.** The human-scored files contain a line of dashes after the score; tuning, evaluation and the baseline
  scored that line as part of the review.

Together these gave 147 of the 300 reviews a different score in evaluation than corpus scoring gives them. With
both corrected, evaluation and corpus scoring agree exactly on all 300.

## Reproducing

```text
python experiments/calibration/retune_comparison.py --space repo --seed 1 --trials 200 --out <dir>/fixed_repo_s1
CORPUS_ANALYSIS_DISABLE_FIXES=F1,F2,F3,F4,F17,F18 python experiments/calibration/retune_comparison.py --space repo --seed 1 --trials 200 --out <dir>/orig_repo_s1
python experiments/calibration/retune_report.py --runs <dir> --out <dir>
```

Neither script writes to `data/` or `results/`. Full printed report and numbers: `results/retune_2026-12-15/`.
The candidate parameter sets are in `summary.json` there (`params`); none was installed.
