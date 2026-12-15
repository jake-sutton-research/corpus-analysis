# Gender and Evaluative Language in Electronic-Music Criticism: A Corpus Analysis of Resident Advisor Reviews

A corpus-linguistics pipeline that collects two decades of Resident Advisor reviews, builds a domain-specific sentiment lexicon, scores every review with a customised VADER analyser calibrated against human judgements, and tests whether favourability differs by the gender of the author and of the artist.

## Overview

This project investigates how favourably electronic-music reviews describe their subjects, and whether that favourability varies with who is writing and who is being written about.

The corpus consists of 20,053 reviews published by Resident Advisor (RA) between 2002 and 2024. Rather than applying an off-the-shelf sentiment tool, the system adapts one to the register of music criticism: it mines the vocabulary of the corpus, re-scores that vocabulary in context, and changes how sentences, quotations and paragraphs contribute to a review's overall score. The resulting scores are compared with 300 reviews scored by human annotators and then analysed statistically across four author-to-artist groups (cisgender men and FLINTA authors writing about cisgender men and FLINTA artists).

## Key Results

### Agreement with human scores

Measured on the 300 human-scored reviews. These are the reviews the parameters were tuned on, so the figures are in-sample; a 5-fold held-out re-tuning gives a Spearman correlation of about 0.41 (`docs/retune_report.md`).

| Analyser | Spearman | Kendall τ-b | Pearson | RMSE | MAE |
|---|---|---|---|---|---|
| Customised analyser | 0.400 | 0.293 | 0.408 | 0.370 | 0.302 |
| Standard VADER | 0.241 | 0.169 | 0.102 | 0.705 | 0.630 |

### Favourability by group

Covers the 12,875 reviews with a gender label for both author and artist.

| Author → Artist | Reviews | Mean score | Median score |
|---|---|---|---|
| Cisgender man → Cisgender man | 10,202 | 0.064 | 0.078 |
| Cisgender man → FLINTA | 1,254 | 0.094 | 0.099 |
| FLINTA → Cisgender man | 994 | 0.098 | 0.108 |
| FLINTA → FLINTA | 425 | 0.135 | 0.128 |

Pairwise tests show small standardised differences between these groups (Cohen's d of about 0.18 to 0.22 on the overall score). The full tables, including Welch t-tests, Mann–Whitney U tests and adjusted p-values, are in `results/original_run/part_B/`.

These results come from a single corpus, one publication, and a 300-review human-scored sample. The agreement between the analyser and human scores is moderate, and the group differences should be read with that measurement quality in mind.

## Research Question

Do Resident Advisor reviews differ in favourability according to the gender of the reviewer and of the artist reviewed, and can a lexicon-based sentiment analyser adapted to music criticism measure that favourability well enough to tell?

The project investigates three related ideas:

- **Domain adaptation of a sentiment lexicon:** Can re-scoring a corpus's own vocabulary, by part of speech and in context, bring a general-purpose analyser closer to human judgements of music reviews?
- **Structure-aware scoring:** Does weighting sentences by what they are about (the artist, the release, the grammatical subject), by quotation type and by position in the review improve on a flat average?
- **Group comparison over time:** Do the four author-to-artist groups differ in favourability, and do those differences change between 2002 and 2024?

## System Architecture

The system consists of six principal stages:

1. Corpus collection.
2. Gender annotation.
3. Corpus mining and lexicon construction.
4. Sentiment scoring.
5. Sampling, human scoring and calibration.
6. Statistical evaluation.

```text
        Resident Advisor review pages
                    |
                    v
           review_scraper.py
                    |
                    v
       20,053 review texts (2002-2024)
                    |
                    v
           review_labeller.py
                    |
                    v
     Author and artist gender labels
                    |
                    v
            corpus_miner.py
                    |
                    v
   Balanced corpus + mined vocabulary
                    |
                    v
           lexicon_builder.py
                    |
                    v
     Domain-specific sentiment lexicon
                    |
                    v
   sentiment/custom_vader + score_corpus
                    |
                    v
          Review-level scores  <------------------+
                    |                             |
                    v                             |
         regression_sampler.py                    |
                    |                             |
                    v                             |
      300 reviews scored by humans                |
                    |                             |
                    v                             |
     Tuning and calibration experiments ----------+
                    |
                    v
          ra_analysis_runner.py
                    |
                    v
   Agreement, group statistics, figures
```

### 1. Corpus Collection

**Implementation:** `review_scraper.py` → `src/corpus_analysis/collection/scraper.py`

The first stage gathers review pages from Resident Advisor and stores each review as a text file with its date, author, artist and title.

Key features include:

- Sampling of review pages within each year.
- Extraction of review text and metadata.
- One file per review, named by date, artist and title.

The collected corpus is stored in `data/raw/reviews/`. Because the source pages can change, this stage cannot be repeated exactly; the stored files are the corpus used in the study.

### 2. Gender Annotation

**Implementation:** `review_labeller.py` → `src/corpus_analysis/annotation/gender_labeller.py`

The second stage assigns a gender category to each review's author and artist using GPT-4o, and files the reviews into the four author-to-artist groups.

Labels are cached (`data/cache/label_cache.json`) so the stage can be resumed, and the grouped reviews are written to `data/processed/gendered_reviews/`.

The labels are used as generated by the model.

### 3. Corpus Mining and Lexicon Construction

**Implementation:** `corpus_miner.py`, `lexicon_builder.py`, `subject_noun_classifier.py`, `lexicon_checker.py`, `restore_modifiers.py`, `coverage_tester.py`

The third stage turns the corpus into a vocabulary and then into a sentiment lexicon.

Mining cleans each review, balances the groups by year through random down-sampling, lemmatises and tags the text with spaCy, and collects every adjective, adverb, noun, verb and subject noun with example sentences.

Each lemma is then sent to GPT-4o with ten example sentences and its default VADER score. The model returns:

- A revised score.
- An action (keep or update).
- A rationale and a confidence.
- An ambivalence flag.
- A modifier type (intensifier, attenuator or negator) where relevant.

Subject nouns are separately classified into four weights according to how directly they refer to the music under review.

The result is a lexicon of 14,762 entries keyed by lemma and part of speech, so that the same word can carry different scores in different grammatical roles.

### 4. Sentiment Scoring

**Implementation:** `src/corpus_analysis/sentiment/` (`custom_vader.py`, `quotes.py`, `loaders.py`, `settings.py`, `score_corpus.py`)

The fourth stage scores every review with an analyser that extends VADER.

Rather than averaging word scores across a whole review, the system scores each sentence and then weights sentences and paragraphs by their role in the review.

Key features include:

- Lookup by lemma and part of speech rather than surface form.
- Intensifiers, attenuators and negators drawn from the lexicon as well as from VADER.
- Detection of quoted spans in ten quotation styles, with separate handling for titles, single words, short phrases and longer passages.
- A sentence score based on the log ratio of positive to negative and neutral proportions.
- Sentence weights for mentions of the artist or title, for subject nouns, for title quotations and for position in the paragraph.
- Paragraph weights for position in the review.
- A count of sentiment-bearing sentences (`eval_sents`) used in later calibration.

The analyser has 25 tunable parameters, stored in `data/config/globals.json`.

### 5. Sampling, Human Scoring and Calibration

**Implementation:** `regression_sampler.py`, `review_analyser.py` (tuning), `experiments/calibration/`, `experiments/regression/`

The fifth stage ties the analyser to human judgement.

A stratified sample of 300 reviews was drawn across group, period and sentiment band, with weights favouring reviews that are informative about the lexicon. These were scored from 0 to 10 by human annotators.

The parameters were then tuned against those scores with Optuna, and a chain of corrections was derived from a series of experiments:

- Fisher-z weighting by the number of sentiment-bearing sentences.
- A magnitude correction.
- A piecewise scale calibration.

Alternative approaches that were explored and not adopted (ten warp families, tail-asymmetry models, bias families, an isotonic calibrator) are included under `experiments/`.

### 6. Statistical Evaluation

**Implementation:** `ra_analysis_runner.py` → `src/corpus_analysis/evaluation/` and `visualisation/`

The final stage evaluates the analyser and compares the groups.

- **Part A** measures rank agreement between analyser and human scores.
- **Part B** compares the four groups: descriptives, Welch t-tests, Mann–Whitney U, effect sizes with Benjamini–Hochberg adjustment, two-way ANOVA with Tukey HSD, yearly trends, regression with robust errors, distribution tests, and a favourability threshold with odds ratios.
- **Part C** produces twenty figures, including rolling means, the gap over time with bootstrap intervals, within-author paired differences, a mixed-effects model and quantile trends.

## Technical Implementation

| Component | Purpose |
|---|---|
| spaCy lemmatisation and tagging | Looks words up by lemma and part of speech |
| Year-by-group balancing | Keeps mined vocabulary from being dominated by the largest group |
| Context-based lexicon re-scoring | Adapts general sentiment scores to the vocabulary of music criticism |
| Quotation detection and typing | Stops titles and quoted material from being scored as the reviewer's own view |
| Subject-noun and name weighting | Gives more weight to sentences about the release and the artist |
| Positional weighting | Reflects the role of opening and closing sentences and paragraphs |
| Stratified sampling for human scoring | Covers groups, periods and sentiment bands in the scored sample |
| Optuna parameter search | Tunes the analyser against human scores |
| Calibration chain | Corrects for review length and compresses or stretches the score scale |
| Group statistics and figures | Tests and visualises differences between author-to-artist groups |
| Test suite | Checks that the stored results can be reproduced from the code |

The implementation is in Python. Code lives in the `corpus_analysis` package, with one command-line entry point per stage in the repository root. File locations are defined once in `paths.py`.

## Research Motivation

A central difficulty in studying evaluation in criticism at scale is that general-purpose sentiment tools are built for other kinds of text.

Music reviews use vocabulary whose evaluative meaning depends on the genre and the context: a word that is negative in everyday use may be praise when applied to a bassline. Reviews also quote track titles and other people's words, discuss artists' earlier work, and place their verdicts in particular parts of the text. A tool that averages word scores over the whole review treats all of this alike.

This project explores an alternative: building the lexicon from the corpus itself, scoring in a way that follows the structure of a review, and checking the result against human readers before using it to compare groups.

The underlying motivation is to ask a question about gender and critical reception with a measurement that has been adapted to, and tested on, the material it is applied to.

## Limitations and Future Work

### In-sample evaluation

The parameters, the calibration constants and the favourability threshold were all fitted on the same 300 reviews that are used to report agreement. Held-out re-tuning gives a similar figure (Spearman about 0.41), with noticeable variation between random seeds.

### Measurement quality

Agreement with human scores is moderate. Group differences smaller than the analyser's error on individual reviews rest on averaging over many reviews, and may reflect systematic features of the analyser as well as of the reviews.

### Unvalidated annotation

Gender labels and lexicon scores were produced by a language model and are used as generated. Inter-annotator agreement for the 300 human scores is not reported.

### Reproducibility of early stages

Collection, annotation and lexicon construction depend on web pages and on a language model, and sampling is unseeded by default. Their stored outputs are the study's data; re-running them will not give identical results.

### Negative reviews

Clearly negative reviews are rare (18 of the 300 human-scored reviews), so the analyser's performance on them rests on very few cases. Handling of negation and intensifiers has little measurable effect on overall agreement.

### Group sizes

The four groups are very unequal (10,202 reviews in the largest, 425 in the smallest), which limits what can be said about the smaller groups, particularly by year.

### Proposed experimental work

Future work could include:

- Scoring a second, held-out set of reviews by several annotators and reporting their agreement.
- Validating a sample of the gender labels and lexicon scores by hand.
- Evaluating the contribution of each component (lexicon, quotation handling, weighting, calibration) separately.
- Comparing the analyser with a fine-tuned or prompted language model on the same human-scored reviews.
- Improving the identification of clearly negative reviews, including the handling of negation.
- Extending the analysis to other publications to test whether the patterns are specific to Resident Advisor.

## Repository Structure

```text
corpus-analysis/
├── src/corpus_analysis/
│   ├── collection/          scraper
│   ├── annotation/          gender labels, model-based sample scorer
│   ├── corpus/              miner, sampler
│   ├── lexicon/             builder, checker, modifier restore, subject nouns
│   ├── sentiment/           analyser, quotation handling, corpus scoring
│   ├── calibration/         tuning, monotone calibrator
│   ├── evaluation/          agreement, baseline, coverage, Parts A and B
│   ├── visualisation/       Part C figures, predicted-against-human plot
│   ├── utils/               credentials, optional seed
│   ├── config.py            behaviour switches
│   └── paths.py             every file location
├── experiments/
│   ├── calibration/         Fisher weighting, bias families, held-out re-tuning
│   ├── regression/          magnitude, tail and error regressions
│   └── exploratory/         exploratory statistics
├── data/
│   ├── raw/reviews/         20,053 review texts
│   ├── processed/           labelled groups, mined corpus, scores, human-scored sample
│   ├── lexicon/             lexicon and subject-noun weights
│   ├── config/              tuned parameters
│   └── cache/
├── results/
│   ├── original_run/        the results reported above
│   ├── retune_2026-12-15/   held-out re-tuning comparison
│   └── reports/             output of new runs
├── tests/                   test suite and reference outputs
├── docs/                    architecture, inventory, findings, reports
├── review_scraper.py … ra_analysis_runner.py   command-line entry points
├── pyproject.toml
└── README.md
```

## Running the Project

To run the project:

1. Clone the repository.
2. Create an environment and install the package (Python 3.11 or newer; pandas must stay on 2.x):

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[test]"
   python -m spacy download en_core_web_sm
   python -c "import nltk; nltk.download('punkt_tab'); nltk.download('vader_lexicon')"
   ```

3. For the four stages that call OpenAI, copy `.env.example` to `.env` and add your key. No key is stored in the code.
4. Run the stage you need from the repository root:

   | Task | Command |
   |---|---|
   | Evaluate against the human scores | `python -m corpus_analysis.evaluation.quick_eval` |
   | Standard VADER baseline | `python -m corpus_analysis.evaluation.baseline_vader` |
   | Group statistics and figures | `python ra_analysis_runner.py --run A B C --plots` |
   | Score the corpus | `python -m corpus_analysis.sentiment.score_corpus` |
   | Tune the parameters | `python review_analyser.py` |
   | Calibration and regression experiments | `python fishers_weighting.py --help` and the other experiment scripts |
   | Earlier data stages | `python review_scraper.py`, `review_labeller.py`, `corpus_miner.py`, `lexicon_builder.py` |

5. Run the checks:

   ```bash
   pytest -m "not slow"     # about 4 minutes
   pytest                   # about 25 minutes
   ```

Scoring, tuning and the earlier data stages overwrite the data files; work on a copy to keep them.

The results reported above were produced before a set of corrections to the analyser (`docs/fixes.md`). To reproduce them exactly, run with the corrections switched off:

```bash
CORPUS_ANALYSIS_LEGACY=1 python -m corpus_analysis.evaluation.quick_eval
```

## Project Significance

This project explores the design of a measurement pipeline for evaluative language in a specialised register.

Its central contribution is the integration of corpus-derived lexicon construction, structure-aware sentence weighting, quotation handling, calibration against human scores and group-level statistical testing into a single workflow, applied to more than twenty years of criticism from one publication.

Rather than treating sentiment analysis as the application of a ready-made tool, it approaches measurement as something to be built for the material, tested against human readers, and reported with its limits.

The project provides a foundation for further investigation into gender and critical reception, domain adaptation of lexicon-based sentiment analysis, and the validation of computational measures in the digital humanities.

## Author

**Jake Sutton**

NLP | Computational Linguistics | Digital Humanities
