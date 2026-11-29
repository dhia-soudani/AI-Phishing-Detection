import pandas as pd

from src.measure_coverage import choose_thresholds, coverage_table, refused_share
from src.train_model import build_pipeline


def _model():
    texts = ["win free money now click here", "cheap pills special offer", "meeting agenda for tomorrow", "please review the report"] * 6
    labels = [1, 1, 0, 0] * 6
    return build_pipeline().set_params(tfidf__min_df=1).fit(texts, labels)


def test_coverage_table_counts_known_words_per_text():
    table = coverage_table(_model(), ["free money zzqx qwvk", "meeting agenda", ""])
    assert list(table["n_words"]) == [4, 2, 0]
    assert list(table["n_known"]) == [2, 2, 0]
    assert list(table["coverage"]) == [0.5, 1.0, 0.0]


def test_thresholds_follow_the_rule_percentile_one_with_a_floor_of_three_words():
    n_words = pd.Series(list(range(1, 201)))  # 1..200
    coverage = pd.Series([i / 200 for i in range(1, 201)])
    min_words, min_coverage = choose_thresholds(n_words, coverage)
    assert min_words == 3  # percentile 1 = 2.99 -> 2, relevé au plancher de 3
    assert abs(min_coverage - 0.015) < 1e-9


def test_thresholds_use_the_percentile_when_it_exceeds_the_floor():
    n_words = pd.Series([50] * 100 + [10])
    coverage = pd.Series([0.9] * 100 + [0.1])
    min_words, min_coverage = choose_thresholds(n_words, coverage)
    assert min_words >= 3 and 0.1 <= min_coverage <= 0.9


def test_refused_share_uses_the_same_condition_as_predict():
    table = pd.DataFrame({"n_words": [10, 2, 10, 10], "coverage": [0.9, 0.9, 0.2, 0.5]})
    assert refused_share(table, min_words=3, min_coverage=0.5) == 0.5  # lignes 2 et 3 refusées
    assert refused_share(table.iloc[0:0], 3, 0.5) == 0.0
