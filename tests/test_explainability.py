import numpy as np

from src.explainability import (
    LIMITS_FR,
    explain_text,
    format_explanation,
    sigmoid,
    term_contributions,
    top_global_terms,
    vocabulary_coverage,
)
from src.train_model import build_pipeline

TOL = 1e-9


def _model():
    texts = [
        "win free money now click here",
        "cheap pills special offer click here",
        "urgent bank offer act now free",
        "meeting agenda for tomorrow morning",
        "please review the attached report today",
        "lunch with the team on friday",
    ] * 4
    labels = [1, 1, 1, 0, 0, 0] * 4
    return build_pipeline().set_params(tfidf__min_df=1).fit(texts, labels)


EMAILS = [
    "free money now, click here",
    "agenda for the meeting tomorrow",
    "please click here for the report",
    "free pills with zzqx qwvk",
    "",
]


def test_contributions_add_up_to_the_models_raw_score():
    model = _model()
    for text in EMAILS:
        intercept, contributions = term_contributions(model, text)
        total = intercept + sum(contributions.values())
        assert abs(total - float(model.decision_function([text])[0])) < TOL, text


def test_score_is_the_sigmoid_of_the_raw_score_and_matches_predict_proba():
    model = _model()
    for text in EMAILS:
        explanation = explain_text(model, text)
        assert abs(explanation.score - float(model.predict_proba([text])[0, 1])) < TOL, text
        assert abs(explanation.score - sigmoid(explanation.raw_score)) < TOL


def test_top_terms_have_the_right_sign_and_order():
    explanation = explain_text(_model(), "free money click here agenda meeting report")
    assert explanation.top_suspicious and explanation.top_legitimate
    assert all(t.contribution > 0 for t in explanation.top_suspicious)
    assert all(t.contribution < 0 for t in explanation.top_legitimate)
    values = [t.contribution for t in explanation.top_suspicious]
    assert values == sorted(values, reverse=True)
    values = [t.contribution for t in explanation.top_legitimate]
    assert values == sorted(values)


def test_top_n_is_respected():
    explanation = explain_text(_model(), "free money click here agenda meeting report", top_n=2)
    assert len(explanation.top_suspicious) <= 2
    assert len(explanation.top_legitimate) <= 2


def test_empty_text_has_only_the_models_constant():
    model = _model()
    explanation = explain_text(model, "")
    assert explanation.top_suspicious == () and explanation.top_legitimate == ()
    assert explanation.n_words == 0 and explanation.coverage == 0.0
    assert abs(explanation.score - sigmoid(explanation.intercept)) < TOL


def test_text_without_any_known_word_gets_the_constant_score():
    model = _model()
    explanation = explain_text(model, "zzqx qwvk bonjour")
    assert explanation.n_active_terms == 0
    assert explanation.coverage == 0.0
    assert abs(explanation.score - sigmoid(explanation.intercept)) < TOL


def test_vocabulary_coverage_counts_known_words():
    model = _model()
    assert vocabulary_coverage(model, "free money zzqx qwvk") == (2, 4)


def test_links_and_tokens_do_not_count_as_words():
    model = _model()
    known, total = vocabulary_coverage(model, "free money http://x.example.com <|NAME|>")
    assert (known, total) == (2, 2)


def test_explanation_uses_the_same_preparation_as_training():
    model = _model()
    plain = explain_text(model, "free money click here")
    with_link = explain_text(model, "FREE money click here http://evil.example.com/x")
    assert abs(plain.raw_score - with_link.raw_score) < TOL


def test_global_terms_have_the_right_signs():
    suspicious, legitimate = top_global_terms(_model(), n=5)
    assert len(suspicious) == len(legitimate) == 5
    assert all(coefficient > 0 for _, coefficient in suspicious[:2])
    assert all(coefficient < 0 for _, coefficient in legitimate[:2])
    assert [c for _, c in suspicious] == sorted((c for _, c in suspicious), reverse=True)


def test_a_model_without_the_expected_steps_is_rejected():
    from sklearn.linear_model import LogisticRegression

    try:
        explain_text(LogisticRegression(), "hello")
    except ValueError:
        return
    raise AssertionError("ValueError attendue")


def test_format_explanation_mentions_score_constant_and_coverage():
    text = format_explanation(explain_text(_model(), "free money click here"))
    assert "Score du modèle" in text and "Constante" in text and "Mots reconnus" in text


def test_limits_are_provided_for_display():
    assert len(LIMITS_FR) >= 3 and all(isinstance(item, str) and item for item in LIMITS_FR)
