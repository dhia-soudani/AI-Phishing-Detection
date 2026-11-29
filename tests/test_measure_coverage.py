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


def test_language_masks_handle_multi_part_values():
    from src.measure_coverage import english_only_mask, non_english_mask

    language = pd.Series(["en", "en;en", "en;en;en", "ru", "ja;zh", "tr;en", " EN ; fr", None, ""], dtype="object")
    assert english_only_mask(language).tolist() == [True, True, True, False, False, False, False, False, False]
    assert non_english_mask(language).tolist() == [False, False, False, True, True, False, False, False, False]


def test_function_word_ratio_counts_common_english_words():
    from src.measure_coverage import function_word_ratio

    model = _model()
    assert function_word_ratio(model, "the money and you") == 0.75
    assert function_word_ratio(model, "zzqx qwvk") == 0.0
    assert function_word_ratio(model, "") == 0.0


def test_describe_group_reports_counts_and_refusals():
    from src.measure_coverage import describe_group

    info = describe_group(_model(), ["free money and you", "zzqx qwvk bonjour merci"], min_words=3, min_coverage=0.5)
    assert info["n"] == 2
    assert info["refused"] == 0.5
    assert 0.0 <= info["median_function_words"] <= 1.0
    empty = describe_group(_model(), [], min_words=3, min_coverage=0.5)
    assert empty["n"] == 0 and empty["refused"] == 0.0
