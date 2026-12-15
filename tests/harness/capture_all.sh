#!/bin/bash
# Usage: capture_all.sh <python> <repo_dir> <out_dir>
# Runs every baseline capture against the scripts in <repo_dir> using their ORIGINAL file names and commands.
PY="$1"; REPO="$2"; OUT="$3"; H="$(cd "$(dirname "$0")" && pwd)"
export MPLBACKEND=Agg PYTHONHASHSEED=0
mkdir -p "$OUT"/{help,runs,analyser,eval,tune,small,runner_out,stat_tester_out}
cd "$REPO" || exit 1
[ -d data/processed/gold_sampled_regression_texts ] && export GOLD_DIR=data/processed/gold_sampled_regression_texts
[ -f src/corpus_analysis/sentiment/custom_vader.py ] && export ANALYSER_PARAM_MODULE=corpus_analysis.sentiment.custom_vader
for f in error_regression tail_regression magnitude_regression fishers_weighting ra_analysis_runner stat_tester; do $PY $f.py --help > "$OUT/help/$f.txt" 2>&1; done
$PY $H/capture_vader_standard.py "$OUT/analyser/vader_standard_fresh.json" > "$OUT/analyser/log_standard.txt" 2>&1
$PY $H/capture_analyser.py "$OUT/analyser" > "$OUT/analyser/log_custom.txt" 2>&1
$PY $H/capture_param_sensitivity.py "$OUT/analyser/param_sensitivity.json" > "$OUT/analyser/param_sensitivity.txt" 2>/dev/null
$PY -c "import review_analyser as ra; ra.quick_eval_main()" > "$OUT/eval/quick_eval_main.txt" 2>/dev/null
$PY -c "import review_analyser as ra; ra.baseline_vader_eval_main()" > "$OUT/eval/baseline_vader_eval_main.fresh.txt" 2>/dev/null
$PY -c "import review_analyser as ra; ra.CustomVADER(*ra.load_lexicon(ra.LEXICON_PATH), ra.load_subject_nouns(ra.SUBJECTS_PATH)); ra.baseline_vader_eval_main()" > "$OUT/eval/baseline_vader_eval_main.after_custom.txt" 2>/dev/null
$PY -c "import review_analyser as ra; ra.calibration()" 2>&1 | tail -n 1 > "$OUT/eval/calibration.lastline.txt"
$PY ra_analysis_runner.py --outdir "$OUT/runner_out" --run A B C --plots > "$OUT/runs/ra_analysis_runner.ABC.txt" 2> "$OUT/runs/ra_analysis_runner.ABC.err"
$PY stat_tester.py --outdir "$OUT/stat_tester_out" --run A B --plots > "$OUT/runs/stat_tester.AB.txt" 2> "$OUT/runs/stat_tester.AB.err"
$PY stat_tester.py --outdir "$OUT/stat_tester_default_out" 2>&1 | tail -n 1 > "$OUT/runs/stat_tester.default.lastline.txt"
( cd "$OUT/runner_out" && find . -type f | sort ) > "$OUT/runner_out_files.txt"
( cd "$OUT/stat_tester_out" && find . -type f | sort ) > "$OUT/stat_tester_out_files.txt"
# long grid searches in parallel
for s in fishers_weighting magnitude_regression error_regression tail_regression plot_eval_sents_vs_human_scores; do
  $PY $s.py > "$OUT/runs/$s.default.txt" 2> "$OUT/runs/$s.default.err" &
done
wait
sed -i '/^\[bench\]/d' "$OUT/runs/plot_eval_sents_vs_human_scores.default.txt"
echo "capture complete: $(find "$OUT" -type f | wc -l) files"
