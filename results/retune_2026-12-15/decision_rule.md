Decision rule, written 15 Dec 2026 before the runs were started
- Reference: original behaviour + committed parameter file, scored on all 300 reviews (its parameters were fitted on these same 300, which favours the reference).
- Candidate: all fixes on + parameters chosen by the repository's tune() (run-block settings), search ranges as written in tune() (primary) and widened (secondary).
- Evidence: out-of-fold scores (5 folds; tune on 4, score the 5th), 3 tuning seeds, predictions averaged over seeds.
- Re-score only if the candidate's out-of-fold Kendall tau-b AND Spearman are above the reference, the paired bootstrap 95% interval (10,000 resamples of reviews) for the Kendall difference excludes 0, and RMSE is not worse.
- Control, reported but not part of the rule: original behaviour re-tuned in the same way.
