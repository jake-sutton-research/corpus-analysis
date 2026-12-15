"""The sentiment analyser, in original-behaviour mode, reproduces the original scripts exactly."""
import json

import pytest

from compare import assert_json_equal, diff_json, load
from conftest import BASE

A = BASE / "analyser"
NEGATION = ["This is not a brilliant record.", "This isn't a brilliant record.", "The album never feels dull.", "Without doubt the best release of the year."]
INTENSIFIER = ["This is a very brilliant record.", "This is an extremely dull record.", "This is a slightly dull record.", "It is sort of good.", "It is kind of boring.", "It is at least interesting."]
QUOTES = ["The opener \"Night Drive\" is a highlight.", "He calls the record \"boring\" in interviews.", "The label describes it as \"a deep and wonderful trip\".",
          "The so-called 'classic' is overrated.", "It's the producer's best work since the '90s.", "The 12\" version is superb."]


def _fixture_rows(path, inputs):
    rows = [r for r in load(path)["sentences"] if r["input"] in inputs]
    assert len(rows) == 2 * len(inputs)  # each input is scored without and with artist-name tokens
    return rows


def test_standard_vader_scores(legacy_analyser):
    assert_json_equal(A / "vader_standard_fresh.json", legacy_analyser / "vader_standard_fresh.json")


def test_standard_vader_created_after_custom_analyser(legacy_analyser):
    """Original behaviour (finding B15): the custom analyser changes the vaderSentiment package for later users."""
    assert_json_equal(A / "vader_standard_after_custom.json", legacy_analyser / "vader_standard_after_custom.json")


def test_parameters_and_defaults(legacy_analyser):
    assert_json_equal(A / "params_effective.json", legacy_analyser / "params_effective.json")
    assert_json_equal(A / "params_defaults.json", legacy_analyser / "params_defaults.json")
    x, y = load(A / "other_constants.json"), load(legacy_analyser / "other_constants.json")
    for k in list(x):
        if k.endswith("_PATH"):  # file locations changed by design
            x.pop(k); y.pop(k)
    assert x == y


def test_lexicon_lookups(legacy_analyser):
    for name in ("loaded_lexicon.json", "loaded_modifier_types.json", "loaded_subject_weights.json", "analyser_state.json"):
        assert_json_equal(A / name, legacy_analyser / name)


def test_negation_handling(legacy_analyser):
    assert not diff_json(_fixture_rows(A / "fixtures_custom.json", NEGATION), _fixture_rows(legacy_analyser / "fixtures_custom.json", NEGATION))


def test_intensifier_handling(legacy_analyser):
    assert not diff_json(_fixture_rows(A / "fixtures_custom.json", INTENSIFIER), _fixture_rows(legacy_analyser / "fixtures_custom.json", INTENSIFIER))


def test_quotation_handling_fixtures(legacy_analyser):
    assert not diff_json(_fixture_rows(A / "fixtures_custom.json", QUOTES), _fixture_rows(legacy_analyser / "fixtures_custom.json", QUOTES))


def test_all_hand_written_fixtures(legacy_analyser):
    assert_json_equal(A / "fixtures_custom.json", legacy_analyser / "fixtures_custom.json")


@pytest.fixture(scope="module")
def gold(legacy_analyser):
    return load(A / "gold_300_custom.json"), load(legacy_analyser / "gold_300_custom.json")


def test_gold_sample_has_300_reviews(gold):
    assert len(gold[0]) == len(gold[1]) == 300 and gold[0].keys() == gold[1].keys()


def test_quotation_detection_on_human_scored_sample(gold):
    exp, act = gold
    assert all(exp[k]["quotes"] == act[k]["quotes"] for k in exp)


def test_linguistic_feature_extraction(gold):
    """Tokens, lemmas, parts of speech and dependency labels of the 300 reviews."""
    exp, act = gold
    assert all(exp[k]["tokens"] == act[k]["tokens"] for k in exp)


def test_sentence_scores_and_multipliers(gold):
    exp, act = gold
    diffs = [d for k in exp for d in diff_json(exp[k]["sentences_evalstyle"], act[k]["sentences_evalstyle"], k)]
    assert not diffs, diffs[:5]


def test_sentiment_aggregation_and_custom_scores(gold):
    """Review-level pos / neg / neu / compound / eval_sents, for both ways the original built name tokens."""
    exp, act = gold
    for style in ("review_evalstyle_names", "review_mainstyle_names"):
        diffs = [d for k in exp for d in diff_json(exp[k][style], act[k][style], f"{k}/{style}")]
        assert not diffs, diffs[:5]


def test_corpus_sample_scores(legacy_analyser):
    assert_json_equal(A / "corpus_sample_vs_committed.json", legacy_analyser / "corpus_sample_vs_committed.json")


def test_calibration_chain_relation_to_committed_scores(legacy_analyser):
    """The committed ra_sentiment.csv equals the current code WITHOUT the last calibration step: pos/neg/neu/eval_sents
    are identical, and applying the cubic scale calibration to the committed compound gives the recomputed one."""
    def scale(u):
        u = max(-1.0, min(1.0, u)); x = abs(u)
        if x <= 0.333: x0, a, b, c, d = 0.0, 0.00000000, 1.65002627, -0.51157844, -0.30174107
        elif x <= 0.667: x0, a, b, c, d = 0.333, 0.48199111, 1.20839362, 0.02212257, -1.60110305
        else: x0, a, b, c, d = 0.667, 0.82794694, 0.68944098, -0.25712833, -0.78815113
        dx = x - x0; f = min(max(a + b * dx + c * dx ** 2 + d * dx ** 3, 0.0), 1.0)
        return (1.0 if u >= 0 else -1.0) * f
    rows = load(legacy_analyser / "corpus_sample_vs_committed.json")
    assert len(rows) == 502
    for rid, v in rows.items():
        for k in ("pos", "neg", "neu", "eval_sents"):
            assert v["recomputed"][k] == v["committed"][k], rid
        assert abs(scale(v["committed"]["compound"]) - v["recomputed"]["compound"]) <= 1e-12, rid
