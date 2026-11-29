import dataclasses
import json

from src.explainability import sigmoid
from src.predict import (
    LABEL_FLAGGED,
    LABEL_NOT_FLAGGED,
    MAX_CHARS,
    PROVISIONAL_GUARDRAIL,
    STATUS_ANALYZED,
    STATUS_EMPTY,
    STATUS_INSUFFICIENT,
    STATUS_LANGUAGE,
    Guardrail,
    analyze_email,
    load_guardrail,
    load_model,
)
from src.train_model import build_pipeline

STRICT = Guardrail(min_words=3, min_coverage=0.5, source="measured")
OFF = Guardrail(min_words=0, min_coverage=0.0, source="measured")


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


def test_empty_and_non_text_inputs_do_not_raise():
    model = _model()
    for value in ("", "   \n\t ", None, 123, []):
        result = analyze_email(value, pipeline=model, guardrail=STRICT)
        assert result.status == STATUS_EMPTY
        assert result.label is None and result.score is None and result.explanation is None
        assert result.url_report.analyses == ()


def test_normal_email_gets_a_label_a_score_and_an_explanation():
    result = analyze_email("win free money now click here", pipeline=_model(), guardrail=STRICT)
    assert result.status == STATUS_ANALYZED
    assert result.label in (LABEL_FLAGGED, LABEL_NOT_FLAGGED)
    assert 0.0 <= result.score <= 1.0
    assert result.explanation is not None and result.explanation.score == result.score


def test_label_follows_the_threshold_and_never_says_legitimate():
    model = _model()
    flagged = analyze_email("win free money now click here", pipeline=model, guardrail=STRICT)
    calm = analyze_email("meeting agenda for tomorrow morning", pipeline=model, guardrail=STRICT)
    assert flagged.score >= 0.5 and flagged.label == LABEL_FLAGGED
    assert calm.score < 0.5 and calm.label == LABEL_NOT_FLAGGED
    assert "legitimate" not in LABEL_NOT_FLAGGED.lower()


def test_unreadable_text_gets_no_score_but_links_are_still_analyzed():
    result = analyze_email("zzqx qwvk bonjour merci http://192.0.2.1/login", pipeline=_model(), guardrail=STRICT)
    assert result.status == STATUS_INSUFFICIENT
    assert result.label is None and result.score is None and result.explanation is None
    assert "non prise en charge" in result.status_message
    ids = {i.id for a in result.url_report.analyses for i in a.indicators}
    assert "ip_host" in ids


def test_too_short_text_is_refused_by_the_word_count():
    result = analyze_email("free money", pipeline=_model(), guardrail=STRICT)
    assert result.status == STATUS_INSUFFICIENT


def test_guardrail_can_be_disabled_by_configuration():
    result = analyze_email("zzqx qwvk bonjour", pipeline=_model(), guardrail=OFF)
    assert result.status == STATUS_ANALYZED
    assert abs(result.score - sigmoid(result.explanation.intercept)) < 1e-9


def test_links_do_not_change_the_model_score():
    model = _model()
    plain = analyze_email("free money click here", pipeline=model, guardrail=STRICT)
    linked = analyze_email("free money click here http://evil.example.com/x", pipeline=model, guardrail=STRICT)
    assert abs(plain.score - linked.score) < 1e-12
    assert linked.url_report.analyses and not plain.url_report.analyses


def test_long_text_is_truncated_with_a_warning_and_the_tail_is_not_analyzed():
    text = "free money click here " * 1500 + " http://192.0.2.9/late"
    assert len(text) > MAX_CHARS
    result = analyze_email(text, pipeline=_model(), guardrail=STRICT)
    assert result.truncated is True
    assert any("tronqué" in w for w in result.warnings)
    assert result.n_chars == len(text)
    assert result.url_report.analyses == ()  # le lien est après la coupure


def test_text_under_the_limit_is_not_truncated():
    result = analyze_email("free money click here", pipeline=_model(), guardrail=STRICT)
    assert result.truncated is False and not any("tronqué" in w for w in result.warnings)


def test_the_result_does_not_keep_the_email_text():
    text = "free money click here xyzzyplugh http://x.example.com/p"
    result = analyze_email(text, pipeline=_model(), guardrail=OFF)
    for field in dataclasses.fields(result):
        assert getattr(result, field.name) != text
    assert "xyzzyplugh" not in repr(result)


def test_same_input_gives_the_same_output():
    model = _model()
    a = analyze_email("urgent bank offer act now http://192.0.2.1/x", pipeline=model, guardrail=STRICT)
    b = analyze_email("urgent bank offer act now http://192.0.2.1/x", pipeline=model, guardrail=STRICT)
    assert a == b


def test_provisional_guardrail_is_announced_in_the_warnings():
    result = analyze_email("win free money now click here", pipeline=_model(), guardrail=PROVISIONAL_GUARDRAIL)
    assert any("provisoires" in w for w in result.warnings)


def test_load_guardrail_reads_a_measured_file(tmp_path):
    path = tmp_path / "guardrail.json"
    path.write_text(json.dumps({"min_words": 7, "min_coverage": 0.61}), encoding="utf-8")
    guardrail = load_guardrail(path)
    assert (guardrail.min_words, guardrail.min_coverage, guardrail.source) == (7, 0.61, "measured")


def test_load_guardrail_falls_back_when_file_is_missing_or_broken(tmp_path):
    assert load_guardrail(tmp_path / "absent.json") == PROVISIONAL_GUARDRAIL
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    assert load_guardrail(broken) == PROVISIONAL_GUARDRAIL
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"min_words": 3}), encoding="utf-8")
    assert load_guardrail(incomplete) == PROVISIONAL_GUARDRAIL


def test_missing_model_gives_a_helpful_error(tmp_path):
    try:
        load_model(str(tmp_path / "absent.joblib"))
    except FileNotFoundError as error:
        assert "train_model" in str(error)
        return
    raise AssertionError("FileNotFoundError attendue")


FRENCH = "Bonjour à tous, je vous écris pour vous informer que la réunion de la semaine prochaine est déplacée."
WITH_LANGUAGE = Guardrail(min_words=3, min_coverage=0.0, source="measured", language_thresholds={"fr": 0.2, "es": 0.2, "de": 0.2})


def test_french_text_is_refused_by_the_language_hint_but_links_are_still_analyzed():
    result = analyze_email(FRENCH + " http://192.0.2.1/login", pipeline=_model(), guardrail=WITH_LANGUAGE)
    assert result.status == STATUS_LANGUAGE
    assert result.label is None and result.score is None and result.explanation is None
    assert "français" in result.status_message and "anglais" in result.status_message
    assert {i.id for a in result.url_report.analyses for i in a.indicators} >= {"ip_host"}


def test_english_text_is_not_affected_by_the_language_hint():
    result = analyze_email("win free money now click here", pipeline=_model(), guardrail=WITH_LANGUAGE)
    assert result.status == STATUS_ANALYZED


def test_without_language_thresholds_french_text_goes_through_the_other_checks():
    off = Guardrail(min_words=0, min_coverage=0.0, source="measured")
    assert analyze_email(FRENCH, pipeline=_model(), guardrail=off).status == STATUS_ANALYZED


def test_load_guardrail_uses_the_language_hint_only_when_adopted(tmp_path):
    base = {"min_words": 4, "min_coverage": 0.36}
    adopted = tmp_path / "adopted.json"
    adopted.write_text(json.dumps({**base, "language_hint": {"adopted": True, "thresholds": {"fr": 0.2, "es": 0.3}}}), encoding="utf-8")
    assert load_guardrail(adopted).language_thresholds == {"fr": 0.2, "es": 0.3}
    refused = tmp_path / "refused.json"
    refused.write_text(json.dumps({**base, "language_hint": {"adopted": False, "thresholds": {"fr": 0.2}}}), encoding="utf-8")
    assert load_guardrail(refused).language_thresholds is None
    broken = tmp_path / "broken_hint.json"
    broken.write_text(json.dumps({**base, "language_hint": {"adopted": True, "thresholds": "oops"}}), encoding="utf-8")
    result = load_guardrail(broken)
    assert (result.min_words, result.min_coverage) == (4, 0.36) and result.language_thresholds is None
    assert load_guardrail(tmp_path / "absent.json").language_thresholds is None
