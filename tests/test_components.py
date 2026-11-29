from app import components as ui
from src.predict import LABEL_FLAGGED, LABEL_NOT_FLAGGED, Guardrail, analyze_email
from src.threat_intelligence import analyze_email_urls
from src.train_model import build_pipeline

STRICT = Guardrail(min_words=3, min_coverage=0.5, source="measured")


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


def _analyze(text):
    return analyze_email(text, pipeline=_model(), guardrail=STRICT)


def test_defang_makes_links_non_clickable():
    assert ui.defang("http://a.example.com/x") == "hxxp://a[.]example[.]com/x"
    assert ui.defang("HTTPS://A.example.com") == "hxxps://A[.]example[.]com"
    assert ui.defang("www.example.com/p") == "www[.]example[.]com/p"
    assert not ui.defang("https://a.example.com/x").startswith("http")


def test_flagged_email_gives_a_warning_banner():
    banner = ui.build_banner(_analyze("win free money now click here"))
    assert banner.kind == "warning" and banner.title == LABEL_FLAGGED
    assert "ne prouve rien" in banner.detail


def test_not_flagged_email_never_looks_safe():
    banner = ui.build_banner(_analyze("meeting agenda for tomorrow morning"))
    assert banner.title == LABEL_NOT_FLAGGED
    assert banner.kind == "info"  # jamais de vert
    assert "pas une garantie" in banner.detail
    assert "sûr" not in banner.detail.lower() and "légitime" not in banner.title.lower()


def test_empty_and_unreadable_emails_get_their_own_banners():
    empty = ui.build_banner(_analyze(""))
    assert empty.kind == "info" and empty.title == "Champ vide" and "collez" in empty.detail.lower()
    unreadable = ui.build_banner(_analyze("zzqx qwvk bonjour merci"))
    assert unreadable.kind == "warning" and "Pas de score" in unreadable.title


def test_score_and_coverage_texts():
    analysis = _analyze("win free money now click here")
    assert ui.score_text(analysis) == f"{analysis.score:.2f}"
    assert ui.coverage_text(analysis).endswith("(100%)")
    assert ui.score_text(_analyze("zzqx qwvk bonjour merci")) == "non affiché"


def test_term_rows_and_constant_text():
    explanation = _analyze("free money click here agenda meeting report").explanation
    rows = ui.term_rows(explanation.top_suspicious)
    assert rows and set(rows[0]) == {"Terme", "Poids"}
    assert rows[0]["Poids"].startswith("+")
    assert all(r["Poids"].startswith("-") for r in ui.term_rows(explanation.top_legitimate))
    assert ui.constant_text(explanation).startswith("Constante du modèle : ")


def test_url_summary_variants():
    assert "Aucun lien détecté" in ui.url_summary(analyze_email_urls("pas de lien ici"))
    assert "L'absence de lien ne prouve pas" in ui.url_summary(analyze_email_urls(""))
    one = ui.url_summary(analyze_email_urls("http://192.0.2.1/login"))
    assert one.startswith("1 lien analysé") and "élevée" in one
    two = ui.url_summary(analyze_email_urls("https://www.example.com/a https://www.example.org/b"))
    assert two.startswith("2 liens analysés") and "aucun indicateur" in two
    many = " ".join(f"https://h{i}.example.com/" for i in range(60))
    assert "sur 60" in ui.url_summary(analyze_email_urls(many))


def test_url_cards_are_sorted_by_severity_and_defanged():
    text = "https://www.example.com/a http://192.0.2.1/login https://bit.ly/x"
    cards = ui.url_cards(analyze_email_urls(text))
    assert [c.severity for c in cards] == ["high", "medium", None]
    assert cards[0].defanged_url == "hxxp://192[.]0[.]2[.]1/login"
    assert cards[2].severity_label == "aucun indicateur"
    first = cards[0].indicators[0]
    assert first.reason and first.caveat and first.severity_label == "élevée"
    assert all("http://" not in c.defanged_url and "https://" not in c.defanged_url for c in cards)


def test_long_titles_and_urls_are_shortened():
    long_url = "http://" + "a" * 300 + ".example.com/" + "b" * 400
    card = ui.url_cards(analyze_email_urls(long_url))[0]
    assert len(card.title) <= ui.MAX_TITLE_CHARS
    assert len(card.defanged_url) <= ui.MAX_URL_CHARS


def test_notices_state_the_english_limit_and_the_privacy_promises():
    assert "anglais" in ui.ENGLISH_NOTICE and "français" in ui.ENGLISH_NOTICE
    assert "aucun lien n'est ouvert" in ui.HEADER_CAPTION.lower()


def test_no_explanation_messages_differ_for_empty_and_unreadable_texts():
    assert "champ est vide" in ui.no_explanation_text(_analyze(""))
    assert "pas lisible" in ui.no_explanation_text(_analyze("zzqx qwvk bonjour merci"))


def test_unsupported_language_gets_its_own_banner_and_message():
    from src.predict import Guardrail

    guardrail = Guardrail(min_words=3, min_coverage=0.0, source="measured", language_thresholds={"fr": 0.2, "es": 0.2, "de": 0.2})
    analysis = analyze_email("Bonjour à tous, je vous écris pour vous informer que la réunion est déplacée.", pipeline=_model(), guardrail=guardrail)
    banner = ui.build_banner(analysis)
    assert banner.kind == "warning" and banner.title == "Langue non prise en charge"
    assert "anglais" in ui.no_explanation_text(analysis)
    assert ui.score_text(analysis) == "non affiché"
