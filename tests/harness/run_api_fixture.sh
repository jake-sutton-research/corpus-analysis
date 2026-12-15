#!/bin/bash
# run_api_fixture.sh <python> <code_dir> <orig|new> <out_dir>
# Runs the four OpenAI-backed scripts against a small fixture with the fake openai package (no network).
PY="$1"; CODE="$2"; LAYOUT="$3"; OUT="$4"; H="$(cd "$(dirname "$0")" && pwd)"; SRCDATA="$5"
W="$OUT/work"; rm -rf "$OUT"; mkdir -p "$W"
if [ "$LAYOUT" = orig ]; then REV=reviews; SAMP=sampled_regression_texts; MIN=cache/corpus_mining.json; C=cache; else REV=data/raw/reviews; SAMP=data/processed/sampled_regression_texts; MIN=data/processed/corpus_mining.json; C=data/cache; fi
( cd "$CODE" && for x in $(ls -A | grep -vE '^(data|results|cache|reviews|gold_sampled_regression_texts|analysis_outputs|tests|docs|\.git)$'); do cp -r "$x" "$W/"; done )
cd "$W"; mkdir -p "$REV" "$SAMP" "$(dirname "$MIN")" "$C" data/lexicon data/config 2>/dev/null
cp "$H"/api_fixture/reviews/* "$REV"/; cp "$H"/api_fixture/sampled/* "$SAMP"/; cp "$H/api_fixture/corpus_mining.json" "$MIN"
export PYTHONPATH="$H/fake_openai" FAKE_OPENAI_LOG="$OUT/requests.raw.jsonl" OPENAI_API_KEY=fixture-key-not-real MPLBACKEND=Agg
for s in review_labeller lexicon_builder subject_noun_classifier sample_analyser; do
  $PY $s.py > "$OUT/$s.stdout.raw" 2> "$OUT/$s.stderr"; echo "$s rc=$?" >> "$OUT/exit_codes.txt"
done
# normalise: sort unordered output (directory listing order), map new locations back to the original names
norm() { sed -e 's|data/raw/reviews|reviews|g; s|data/processed/sampled_regression_texts|sampled_regression_texts|g; s|data/processed/gendered_reviews|gendered_reviews|g; s|data/lexicon/|cache/|g; s|data/processed/|cache/|g; s|data/cache/|cache/|g'; }
for s in review_labeller sample_analyser; do norm < "$OUT/$s.stdout.raw" | sort > "$OUT/$s.stdout.txt"; done
for s in lexicon_builder subject_noun_classifier; do norm < "$OUT/$s.stdout.raw" > "$OUT/$s.stdout.txt"; done
sort "$OUT/requests.raw.jsonl" > "$OUT/requests.sorted.jsonl"
mkdir -p "$OUT/files"
if [ "$LAYOUT" = orig ]; then
  cp cache/label_cache.json cache/lexicon_cache.json cache/vader_custom_lexicon.txt cache/subject_nouns.json "$OUT/files/"; cp -r gendered_reviews "$OUT/files/gendered_reviews"; cp -r sampled_regression_texts "$OUT/files/sampled_after_scoring"
else
  cp data/cache/label_cache.json data/lexicon/lexicon_cache.json data/lexicon/vader_custom_lexicon.txt data/lexicon/subject_nouns.json "$OUT/files/"; cp -r data/processed/gendered_reviews "$OUT/files/gendered_reviews"; cp -r data/processed/sampled_regression_texts "$OUT/files/sampled_after_scoring"
fi
rm -f "$OUT"/*.raw "$OUT"/*.raw.jsonl; rm -rf "$W"
echo "api fixture run complete: $(cat "$OUT/exit_codes.txt" | tr '\n' ' ') requests=$(wc -l < "$OUT/requests.sorted.jsonl")"
