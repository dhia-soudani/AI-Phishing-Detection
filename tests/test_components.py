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
    assert "proves nothing" in banner.detail


def test_not_flagged_email_never_looks_safe():
    banner = ui.build_banner(_analyze("meeting agenda for tomorrow morning"))
    assert banner.title == LABEL_NOT_FLAGGED
    assert banner.kind == "info"  # never green
    assert "not a guarantee" in banner.detail
    assert "safe" not in banner.detail.lower() and "legitimate" not in banner.title.lower()


def test_empty_and_unreadable_emails_get_their_own_banners():
    empty = ui.build_banner(_analyze(""))
    assert empty.kind == "info" and empty.title == "Empty field" and "paste" in empty.detail.lower()
    unreadable = ui.build_banner(_analyze("zzqx qwvk bonjour merci"))
    assert unreadable.kind == "warning" and "No score" in unreadable.title


def test_score_and_coverage_texts():
    analysis = _analyze("win free money now click here")
    assert ui.score_text(analysis) == f"{analysis.score:.2f}"
    assert ui.coverage_text(analysis).endswith("(100%)")
    assert ui.score_text(_analyze("zzqx qwvk bonjour merci")) == "not shown"


def test_term_rows_and_constant_text():
    explanation = _analyze("free money click here agenda meeting report").explanation
    rows = ui.term_rows(explanation.top_suspicious)
    assert rows and set(rows[0]) == {"Terme", "Poids"}
    assert rows[0]["Poids"].startswith("+")
    assert all(r["Poids"].startswith("-") for r in ui.term_rows(explanation.top_legitimate))
    assert ui.constant_text(explanation).startswith("Model constant: ")


def test_url_summary_variants():
    assert "No link found" in ui.url_summary(analyze_email_urls("no link here"))
    assert "does not prove" in ui.url_summary(analyze_email_urls(""))
    one = ui.url_summary(analyze_email_urls("http://192.0.2.1/login"))
    assert one.startswith("1 link analyzed") and "high" in one
    two = ui.url_summary(analyze_email_urls("https://www.example.com/a https://www.example.org/b"))
    assert two.startswith("2 links analyzed") and "no indicator" in two
    many = " ".join(f"https://h{i}.example.com/" for i in range(60))
    assert "out of 60" in ui.url_summary(analyze_email_urls(many))


def test_url_cards_are_sorted_by_severity_and_defanged():
    text = "https://www.example.com/a http://192.0.2.1/login https://bit.ly/x"
    cards = ui.url_cards(analyze_email_urls(text))
    assert [c.severity for c in cards] == ["high", "medium", None]
    assert cards[0].defanged_url == "hxxp://192[.]0[.]2[.]1/login"
    assert cards[2].severity_label == "no indicator"
    first = cards[0].indicators[0]
    assert first.reason and first.caveat and first.severity_label == "high"
    assert all("http://" not in c.defanged_url and "https://" not in c.defanged_url for c in cards)


def test_long_titles_and_urls_are_shortened():
    long_url = "http://" + "a" * 300 + ".example.com/" + "b" * 400
    card = ui.url_cards(analyze_email_urls(long_url))[0]
    assert len(card.title) <= ui.MAX_TITLE_CHARS
    assert len(card.defanged_url) <= ui.MAX_URL_CHARS


def test_notices_state_the_english_limit_and_the_privacy_promises():
    assert "English" in ui.ENGLISH_NOTICE and "French" in ui.ENGLISH_NOTICE
    assert "no link is ever opened" in ui.HEADER_CAPTION.lower()


def test_no_explanation_messages_differ_for_empty_and_unreadable_texts():
    assert "field is empty" in ui.no_explanation_text(_analyze(""))
    assert "not readable" in ui.no_explanation_text(_analyze("zzqx qwvk bonjour merci"))


def test_unsupported_language_gets_its_own_banner_and_message():
    from src.predict import Guardrail

    guardrail = Guardrail(min_words=3, min_coverage=0.0, source="measured", language_thresholds={"fr": 0.2, "es": 0.2, "de": 0.2})
    analysis = analyze_email("Bonjour à tous, je vous écris pour vous informer que la réunion est déplacée.", pipeline=_model(), guardrail=guardrail)
    banner = ui.build_banner(analysis)
    assert banner.kind == "warning" and banner.title == "Unsupported language"
    assert "English" in ui.no_explanation_text(analysis)
    assert ui.score_text(analysis) == "not shown"


# --- HTML building blocks -------------------------------------------------------------------

import re as _re

EVIL = '<script>alert(1)</script> "quoted" & <img src=x onerror=alert(2)>'


def _is_markdown_safe(markup: str) -> bool:
    """Single block: no blank line and no leading indentation, so Markdown leaves the HTML alone."""
    return "\n" not in markup and not markup.startswith(" ")


def test_banner_tones_follow_the_state():
    assert ui.build_banner(_analyze("win free money now click here")).tone == "alert"
    assert ui.build_banner(_analyze("meeting agenda for tomorrow morning")).tone == "calm"
    assert ui.build_banner(_analyze("zzqx qwvk bonjour merci")).tone == "caution"
    assert ui.build_banner(_analyze("")).tone == "neutral"


def test_every_builder_escapes_dynamic_values():
    from src.explainability import TermContribution
    from src.threat_intelligence import SEVERITY_RANK  # noqa: F401

    banner = ui.Banner("warning", EVIL, EVIL, "alert")
    terms = (TermContribution(EVIL, 0.5), TermContribution("b", -0.2))
    outputs = [
        ui.hero_html(EVIL, EVIL),
        ui.notice_html(EVIL),
        ui.note_html(EVIL),
        ui.verdict_html(banner),
        ui.summary_html(EVIL),
        ui.limits_html([EVIL]),
        ui.terms_block_html(EVIL, terms, "suspicious", 0.5),
        ui.severity_chip_html("high", EVIL),
    ]
    card = ui.url_cards(analyze_email_urls("http://192.0.2.1/<script>alert(1)</script>"))[0]
    outputs.append(ui.indicators_html(card))
    for markup in outputs:
        assert "<script" not in markup and "<img" not in markup  # nothing from the input becomes a tag
    assert "&lt;script&gt;" in ui.note_html(EVIL)


def test_builders_return_single_block_markup():
    analysis = _analyze("win free money now click here http://192.0.2.1/login")
    explanation = analysis.explanation
    scale = ui.explanation_scale(explanation)
    cards = ui.url_cards(analysis.url_report)
    outputs = [
        ui.hero_html("t", "s"), ui.notice_html("n"), ui.note_html("n"), ui.verdict_html(ui.build_banner(analysis)),
        ui.score_card_html(analysis), ui.coverage_card_html(analysis), ui.links_card_html(analysis.url_report),
        ui.terms_block_html("T", explanation.top_suspicious, "suspicious", scale),
        ui.terms_block_html("T", (), "legitimate", scale), ui.summary_html("x"), ui.indicators_html(cards[0]),
        ui.limits_html(analysis.limits),
    ]
    for markup in outputs:
        assert _is_markdown_safe(markup), markup[:60]
        assert markup.count("<div") >= markup.count("</div>") - 1 or "<ul" in markup


def test_css_is_one_block_without_a_style_breakout():
    assert "\n" not in ui.CSS and "</style" not in ui.CSS.lower() and "<" not in ui.CSS
    assert ui.CSS.count("{") == ui.CSS.count("}")


def test_score_card_shows_a_bar_and_a_threshold_tick_only_when_there_is_a_score():
    scored = ui.score_card_html(_analyze("win free money now click here"))
    assert "pd-fill" in scored and "pd-tick" in scored and "<span>0.5</span>" in scored
    width = float(_re.search(r"pd-fill\" style=\"width:([0-9.]+)%", scored).group(1))
    assert 0.0 <= width <= 100.0
    unscored = ui.score_card_html(_analyze("zzqx qwvk bonjour merci"))
    assert "not shown" in unscored and "pd-fill" not in unscored


def test_coverage_card_keeps_the_original_wording_in_two_parts():
    analysis = _analyze("win free money now click here")
    card = ui.coverage_card_html(analysis)
    assert "Vocabulary coverage" in card and "100%" in card and "words recognized" in card
    assert ui.coverage_text(analysis).startswith(ui.coverage_detail(analysis))


def test_links_card_variants():
    assert "No link found." in ui.links_card_html(analyze_email_urls("nothing here"))
    risky = ui.links_card_html(analyze_email_urls("http://192.0.2.1/login"))
    assert "pd-sev-high" in risky and "Most severe indicator" in risky
    clean = ui.links_card_html(analyze_email_urls("https://www.example.com/a"))
    assert "No indicator." in clean


def test_term_bars_are_scaled_on_a_common_maximum():
    from src.explainability import TermContribution

    left = (TermContribution("big", 0.40), TermContribution("half", 0.20))
    right = (TermContribution("other", -0.10),)
    html_left = ui.terms_block_html("L", left, "suspicious", 0.40)
    html_right = ui.terms_block_html("R", right, "legitimate", 0.40)
    widths_left = [float(w) for w in _re.findall(r"width:([0-9.]+)%", html_left)]
    widths_right = [float(w) for w in _re.findall(r"width:([0-9.]+)%", html_right)]
    assert widths_left == [100.0, 50.0] and widths_right == [25.0]
    assert "+0.40" in html_left and "-0.10" in html_right
    assert "(no term)" in ui.terms_block_html("R", (), "legitimate", 0.0)
    assert "width:0.0%" in ui.terms_block_html("L", (TermContribution("x", 0.0),), "suspicious", 0.0)


def test_indicator_rows_carry_severity_chips_reason_and_limit():
    card = ui.url_cards(analyze_email_urls("http://192.0.2.1:8080/account/login"))[0]
    markup = ui.indicators_html(card)
    assert markup.count("pd-ind\"") == len(card.indicators)
    assert "pd-sev-high" in markup and "ip_host" in markup and "Limit: " in markup


def test_limits_list_has_one_item_per_limit():
    assert ui.limits_html(["a", "b", "c"]).count("<li>") == 3


from datetime import datetime, timedelta


def test_results_panel_levels_and_indicators():
    flagged = _analyze("win free money now click here")
    assert ui.signal_level(flagged) in ("medium", "high")
    kinds = [lv for lv, _ in ui.key_indicators(flagged)]
    assert kinds and len(kinds) <= ui.MAX_INDICATORS
    calm = _analyze("meeting agenda for tomorrow morning")
    assert ui.signal_level(calm) == "low"  # never a "safe" level
    assert ui.signal_level(_analyze("zzqx qwvk bonjour merci")) == "info"
    assert ui.signal_level(_analyze("")) == "info"


def test_results_panel_is_single_block_and_has_no_green():
    for text in ("win free money now click here", "meeting agenda for tomorrow morning", "zzqx qwvk bonjour merci", ""):
        markup = ui.results_panel_html(_analyze(text))
        assert _is_markdown_safe(markup)
        assert "Key Indicators" in markup and "<script" not in markup
    assert "No analysis yet" in ui.results_panel_html(None)
    scored = ui.results_panel_html(_analyze("win free money now click here"))
    assert "conic-gradient" in scored and "Model score" in scored


def test_recent_activity_stores_no_text_and_shows_relative_time():
    now = datetime(2026, 12, 8, 22, 0, 0)
    entry = ui.activity_entry(_analyze("win free money now click here"), now - timedelta(minutes=5))
    assert set(entry) == {"label", "level", "ts"}
    markup = ui.recent_activity_html([entry], now)
    assert _is_markdown_safe(markup) and "5 min ago" in markup
    assert "No analysis yet" in ui.recent_activity_html([], now)
    evil = {"label": EVIL, "level": "nope", "ts": now}
    assert "<script" not in ui.recent_activity_html([evil], now)
    assert len(_re.findall("sm-act-row", ui.recent_activity_html([entry] * 9, now))) == ui.MAX_ACTIVITY


def test_page_chrome_builders():
    for markup in (ui.sidebar_brand_html(), ui.sidebar_badge_html(), ui.user_chip_html(), ui.topic_cards_html(), ui.tool_title_html()):
        assert _is_markdown_safe(markup)
    assert "<script" not in ui.hero_html(EVIL, EVIL, EVIL)
    assert "sm-status" in ui.hero_html("t", "s", "Local analysis") and "sm-status" not in ui.hero_html("t", "s")
def test_search_tips_matches_every_word_and_ignores_empty_queries():
    assert ui.search_tips("") == [] and ui.search_tips("   ") == []
    assert ui.search_tips("urgency")[0][0] == "Manufactured urgency"
    assert ui.search_tips("evil domain") and not ui.search_tips("zzzzqx")
    assert len(ui.search_tips("a", limit=2)) <= 2


def test_search_samples_uses_id_and_subject():
    samples = {"cred_04": {"subject": "Verify your account"}, "spam_01": {"subject": "Cheap pills"}}
    assert ui.search_samples("cred 04", samples) == ["cred_04"]
    assert ui.search_samples("pills", samples) == ["spam_01"]
    assert ui.search_samples("nothing", samples) == []


def test_tip_hits_are_escaped_single_block_markup():
    markup = ui.tip_hits_html([(EVIL, EVIL)])
    assert _is_markdown_safe(markup) and "<script" not in markup and "<img" not in markup
    assert ui.tip_hits_html([]) == ""
