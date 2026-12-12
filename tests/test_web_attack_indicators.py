"""Tests for the XSS-like, CSRF-like and phishing-trick patterns (no model needed)."""
from app import components as ui
from src.threat_intelligence import analyze_email_urls, analyze_url
from src.web_attack_indicators import CATALOG, CATEGORY_ORDER, markup_findings, url_findings

EVIL = '<script>alert(1)</script> "quoted" & <img src=x onerror=alert(2)>'


def _ids(findings):
    return {f.id for f in findings}


def _link_ids(url):
    return {i.id for i in analyze_url(url).indicators}


def test_catalog_is_complete_and_well_formed():
    for indicator_id, (category, severity, reason, caveat) in CATALOG.items():
        assert category in CATEGORY_ORDER and severity in ("info", "low", "medium", "high")
        assert reason and caveat, indicator_id


def test_xss_like_patterns_in_a_link():
    assert "url_script_tag" in _ids(url_findings("https://shop.example.com/s?q=%3Cscript%3Ealert(1)%3C/script%3E"))
    assert "url_script_tag" in _ids(url_findings("https://shop.example.com/s?q=%253Cscript%253E"))  # double encoded
    assert "double_encoding" in _ids(url_findings("https://shop.example.com/s?q=%253Cb%253E"))
    assert "url_script_scheme" in _ids(url_findings("https://shop.example.com/go?u=javascript:alert(1)"))
    assert "url_event_handler" in _ids(url_findings("https://shop.example.com/s?q=%22%20onerror=x"))
    assert "url_markup_injection" in _ids(url_findings("https://shop.example.com/s?q=%3Ciframe%20src=x%3E"))


def test_csrf_like_patterns_in_a_link():
    assert "csrf_sensitive_action" in _ids(url_findings("https://bank.example.com/account/delete?id=4"))
    assert "csrf_sensitive_action" not in _ids(url_findings("https://bank.example.com/account/delete?id=4&csrf_token=abc"))
    assert "csrf_money_params" in _ids(url_findings("https://bank.example.com/pay?to=123&amount=50"))
    assert "csrf_money_params" not in _ids(url_findings("https://shop.example.com/item?amount=2"))


def test_normal_links_and_prose_raise_nothing():
    for url in ("https://www.example.com/a", "https://example.com/unsubscribe?id=4",
                "https://example.com/reset-password?token=abc", "https://example.com/search?q=hello+world"):
        assert url_findings(url) == [], url
    prose = "JavaScript: The Good Parts is a book. Please remove the old files and delete nothing."
    assert markup_findings(prose) == [] and markup_findings("") == [] and markup_findings(None) == []


def test_markup_patterns():
    assert "html_script_tag" in _ids(markup_findings("<p>hi</p><script>x()</script>"))
    assert "html_event_handler" in _ids(markup_findings('<img src="a.png" onerror="x()">'))
    assert "html_script_scheme" in _ids(markup_findings('<a href="javascript:void(0)">x</a>'))
    assert "html_embed_tag" in _ids(markup_findings('<iframe src="http://a.example.org"></iframe>'))
    assert "html_meta_refresh" in _ids(markup_findings('<meta http-equiv="refresh" content="0;url=http://a.example.org">'))
    form = '<form action="http://collect.example.net/p"><input type="password" name="p"></form>'
    assert {"html_password_form", "html_external_form"} <= _ids(markup_findings(form))
    assert "html_autosubmit_form" in _ids(markup_findings(form + "<script>document.forms[0].submit()</script>"))
    img = '<img src="https://bank.example.com/transfer?to=1&amount=9">'
    assert "html_sensitive_resource" in _ids(markup_findings(img))
    assert "html_sensitive_resource" not in _ids(markup_findings('<img src="https://cdn.example.com/logo.png">'))


def test_link_text_mismatch_only_when_the_visible_domain_differs():
    bad = '<a href="http://secure-paypal.example.net/login">https://www.paypal.com/account</a>'
    assert "link_text_mismatch" in _ids(markup_findings(bad))
    same = '<a href="https://www.paypal.com/login">https://paypal.com/account</a>'
    assert "link_text_mismatch" not in _ids(markup_findings(same))
    words = '<a href="https://www.paypal.com/login">Sign in to your account</a>'
    assert "link_text_mismatch" not in _ids(markup_findings(words))


def test_new_indicators_are_merged_with_a_category():
    ids = {i.id: i.category for i in analyze_url("https://bank.example.com/pay?to=1&amount=5").indicators}
    assert ids["csrf_money_params"] == "csrf"
    assert analyze_url("https://www.example.com/a").indicators == ()
    report = analyze_email_urls('<script>x()</script> https://www.example.com/a')
    assert [i.id for i in report.content_indicators] == ["html_script_tag"]
    assert report.highest_severity == "high"


def test_adversarial_input_stays_fast_and_never_raises():
    import time

    start = time.time()
    for blob in ("<a href=x " * 2000, "<form " * 3000, "<img src=" * 2000, "<" * 20000, "%25" * 5000):
        analyze_email_urls(blob[:20000])
    assert time.time() - start < 5


def test_ui_groups_every_indicator_by_family():
    report = analyze_email_urls(
        '<a href="http://secure-paypal.example.net/login">https://www.paypal.com/x</a> '
        "https://shop.example.com/s?q=%3Cscript%3E https://bank.example.com/pay?to=1&amount=5"
    )
    rows = ui.web_attack_rows(report)
    assert set(rows) == set(CATEGORY_ORDER)
    assert all(rows[cat] for cat in CATEGORY_ORDER)
    for cat in CATEGORY_ORDER:
        levels = [ui.SEVERITY_RANK[r["severity"]] for r in rows[cat]]
        assert levels == sorted(levels, reverse=True)
    markup = ui.web_attacks_html(report)
    assert "\n" not in markup and not markup.startswith(" ")
    assert markup.count("pd-card-label") >= 3 and "XSS-like" in markup and "CSRF-like" in markup


def test_ui_escapes_and_handles_empty_reports():
    markup = ui.web_attacks_html(analyze_email_urls(EVIL))
    assert "<script" not in markup and "<img" not in markup
    empty = ui.web_attacks_html(analyze_email_urls("nothing here"))
    assert empty.count("none found") == 3
    card = ui.url_cards(analyze_email_urls("http://192.0.2.1/login"))[0]
    assert "pd-cat" in ui.indicators_html(card) and card.assessment.startswith("Strong warning")
    assert ui.assessment_text(None).startswith("No sign found")


def test_summary_and_card_mention_markup_findings():
    report = analyze_email_urls("<script>x()</script>")
    assert "1 suspicious pattern found in the email markup" in ui.url_summary(report)
    card = ui.links_card_html(report)
    assert "pd-sev-high" in card and "No link found" not in card