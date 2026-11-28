"""Tests du module d'analyse d'URLs.

Toutes les données de test utilisent des domaines réservés (example.com/net/org),
des domaines de raccourcisseurs publics écrits seulement comme texte (jamais ouverts)
et des adresses IP de documentation (192.0.2.x, 2001:db8::/32).
"""
from pathlib import Path

import src.threat_intelligence as ti
from src.threat_intelligence import (
    MAX_URLS,
    analyze_email_urls,
    analyze_url,
    extract_urls,
)


def ids(url: str) -> set[str]:
    return {i.id for i in analyze_url(url).indicators}


# --- Extraction ---------------------------------------------------------------


def test_empty_and_missing_email():
    for value in ("", "   \n", None, 123):
        report = analyze_email_urls(value)
        assert report.analyses == ()
        assert report.highest_severity is None
        assert report.truncated is False


def test_plain_text_without_link():
    assert extract_urls("Hello, the meeting is at 10:00. See you soon.") == ([], 0)


def test_single_url_extracted_with_host():
    report = analyze_email_urls("Please visit https://www.example.com/news today")
    assert [a.url for a in report.analyses] == ["https://www.example.com/news"]
    assert report.analyses[0].host == "www.example.com"


def test_trailing_punctuation_and_wrappers_are_removed():
    cases = {
        "Go to http://a.example.com/x.": "http://a.example.com/x",
        "Go to (http://a.example.com/x) now": "http://a.example.com/x",
        'Go to "http://a.example.com/x", please': "http://a.example.com/x",
        "Go to <http://a.example.com/x>": "http://a.example.com/x",
        "Really? http://a.example.com/x?": "http://a.example.com/x",
    }
    for text, expected in cases.items():
        assert extract_urls(text)[0] == [expected], text


def test_balanced_parenthesis_is_kept():
    assert extract_urls("see http://example.com/a_(b)")[0] == ["http://example.com/a_(b)"]


def test_duplicates_are_removed_and_order_is_kept():
    text = "http://b.example.com http://a.example.com http://b.example.com"
    assert extract_urls(text) == (["http://b.example.com", "http://a.example.com"], 2)


def test_www_without_scheme_is_extracted_but_not_flagged_as_http():
    urls, _ = extract_urls("Open www.example.com/page now")
    assert urls == ["www.example.com/page"]
    assert "no_https" not in ids("www.example.com/page")


def test_bare_domains_are_ignored_in_v1():
    assert extract_urls("see example.com/login or file.txt, e.g. this")[0] == []


def test_dataset_placeholders_are_not_urls():
    assert extract_urls("go to [URL] or <|URL|> now")[0] == []


def test_defanged_links_are_recovered():
    urls, _ = extract_urls("Blocked: hxxps://example[.]com/login and hxxp://a(.)example[.]net/x")
    assert urls == ["https://example.com/login", "http://a.example.net/x"]


def test_uppercase_scheme_and_host():
    analysis = analyze_url("HTTP://WWW.EXAMPLE.COM/A")
    assert analysis.host == "www.example.com"
    assert "no_https" in {i.id for i in analysis.indicators}


def test_url_cap_and_truncation_flag():
    text = " ".join(f"http://host{i}.example.com/" for i in range(MAX_URLS + 10))
    report = analyze_email_urls(text)
    assert len(report.analyses) == MAX_URLS
    assert report.total_unique == MAX_URLS + 10
    assert report.truncated is True


def test_no_truncation_flag_under_cap():
    assert analyze_email_urls("http://a.example.com http://b.example.com").truncated is False


# --- URLs mal formées : jamais d'exception ------------------------------------


def test_malformed_urls_do_not_raise():
    bad = [
        "http://[abc/x",
        "http://example.com:99999/x",
        "http://example.com:abc/x",
        "http:///only-a-path",
        "http://@",
        "http://%",
        "http://[::1",
        "www.",
    ]
    for url in bad:
        analysis = analyze_url(url)
        assert isinstance(analysis.indicators, tuple), url


def test_unreadable_url_is_reported():
    for url in ("http://[abc/x", "http://example.com:99999/x", "http:///only-a-path"):
        analysis = analyze_url(url)
        assert analysis.host is None
        assert {i.id for i in analysis.indicators} == {"unreadable_url"}, url


def test_malformed_url_inside_email_does_not_break_report():
    report = analyze_email_urls("bad http://[abc/x and good https://www.example.com/")
    assert len(report.analyses) == 2


# --- Indicateurs --------------------------------------------------------------


def test_ordinary_https_link_has_no_indicator():
    assert ids("https://www.example.com/news") == set()


def test_ip_host_variants():
    for url in (
        "http://192.0.2.1/login",
        "http://3232235777/",
        "http://0xC0.0x00.0x02.0x01/",
        "http://0300.0250.0.1/",
        "http://[2001:db8::1]/",
    ):
        assert "ip_host" in ids(url), url


def test_domain_is_not_an_ip():
    assert "ip_host" not in ids("https://www.example.com/")


def test_userinfo_at_sign():
    analysis = analyze_url("http://bank.example.com@evil.example.net/login")
    assert analysis.host == "evil.example.net"
    assert "userinfo_at" in {i.id for i in analysis.indicators}


def test_punycode_and_unicode_hosts():
    assert "punycode_idn" in ids("http://xn--exmple-cua.example.com/")
    assert "punycode_idn" in ids("http://exämple.example.com/")


def test_url_shortener_matches_exact_and_subdomain_only():
    assert "url_shortener" in ids("https://bit.ly/abc")
    assert "url_shortener" in ids("https://www.bit.ly/abc")
    assert "url_shortener" not in ids("https://evilbit.ly/abc")
    assert "url_shortener" not in ids("https://www.example.com/bit.ly")


def test_brand_in_subdomain():
    assert "brand_in_subdomain" in ids("https://paypal.verify.example.net/")
    assert "brand_in_subdomain" in ids("https://secure-paypal.example.net/")
    assert "brand_in_subdomain" in ids("https://secure-paypal.com/")


def test_brand_on_its_own_domain_or_inside_a_word_is_not_flagged():
    assert "brand_in_subdomain" not in ids("https://www.paypal.com/signin")
    assert "brand_in_subdomain" not in ids("https://applepie.example.com/")
    assert "brand_in_subdomain" not in ids("https://example.com/paypal")


def test_encoded_host():
    assert "encoded_host" in ids("http://exa%6dple.example.com/")


def test_many_subdomains_threshold():
    assert "many_subdomains" in ids("https://a.b.c.d.example.com/")
    assert "many_subdomains" not in ids("https://a.b.c.example.com/")


def test_second_level_suffix_is_not_counted_as_subdomain():
    assert "many_subdomains" not in ids("https://a.b.c.example.co.uk/")
    assert "many_subdomains" in ids("https://a.b.c.d.example.co.uk/")


def test_http_versus_https():
    assert "no_https" in ids("http://www.example.com/")
    assert "no_https" not in ids("https://www.example.com/")


def test_unusual_tld():
    assert "unusual_tld" in ids("https://www.example.xyz/")
    assert "unusual_tld" not in ids("https://www.example.com/")


def test_nonstandard_port():
    assert "nonstandard_port" in ids("https://www.example.com:8443/")
    assert "nonstandard_port" not in ids("https://www.example.com:443/")
    assert "nonstandard_port" not in ids("http://www.example.com:80/")


def test_hyphen_heavy_and_long_url():
    assert "hyphen_heavy" in ids("https://a-b-c-d.example.com/")
    assert "hyphen_heavy" in ids("https://www.example.com/" + "a" * 100)
    assert "hyphen_heavy" not in ids("https://www.example.com/a")


def test_redirect_parameter_even_when_encoded():
    assert "redirect_param" in ids("https://www.example.com/r?u=http%3A%2F%2Fexample.net%2Fx")
    assert "redirect_param" in ids("https://www.example.com/r?u=https://example.net/x")
    assert "redirect_param" not in ids("https://www.example.com/r?page=2")


def test_credential_words_in_path():
    assert "credential_words" in ids("https://www.example.com/account/login")
    assert "credential_words" in ids("https://www.example.com/Sign-In")
    assert "credential_words" not in ids("https://www.example.com/news")


def test_known_legitimate_brand_infrastructure_is_not_flagged():
    for url in (
        "https://www.impots.gouv.fr/portail",
        "https://outlook.office365.com/owa",
        "https://m.media-amazon.com/images/x.jpg",
        "https://images-na.ssl-images-amazon.com/x.jpg",
        "https://www.google-analytics.com/ga.js",
    ):
        assert "brand_in_subdomain" not in ids(url), url


def test_lookalikes_of_those_hosts_are_still_flagged():
    for url in (
        "https://media-amazon.example.net/x",
        "https://outlook.office365.example.com/owa",
        "https://impots.gouv.example.net/portail",
        "https://google-analytics.example.org/ga.js",
    ):
        assert "brand_in_subdomain" in ids(url), url


def test_ambiguous_brand_is_matched_only_as_an_exact_subdomain():
    assert "brand_in_subdomain" in ids("https://orange.example.net/")
    assert "brand_in_subdomain" not in ids("https://orange-county-homes.example.com/")
    assert "brand_in_subdomain" not in ids("https://orange-county-homes.com/")


# --- Rapport ------------------------------------------------------------------


def test_every_indicator_has_reason_and_caveat():
    for severity, reason, caveat in ti._CATALOG.values():
        assert severity in ti.SEVERITY_RANK
        assert reason.strip() and caveat.strip()


def test_indicators_are_sorted_by_severity():
    analysis = analyze_url("http://192.0.2.1:8080/account/login")
    severities = [ti.SEVERITY_RANK[i.severity] for i in analysis.indicators]
    assert severities == sorted(severities, reverse=True)
    assert analysis.highest_severity == "high"


def test_suspicious_message_with_several_links():
    text = (
        "Your account is suspended. Verify now: http://192.0.2.7/login\n"
        "or via http://paypal.verify.example.net/update and https://bit.ly/x1\n"
        "Support: https://www.example.com/help"
    )
    report = analyze_email_urls(text)
    assert len(report.analyses) == 4
    assert report.highest_severity == "high"
    by_host = {a.host: {i.id for i in a.indicators} for a in report.analyses}
    assert "ip_host" in by_host["192.0.2.7"]
    assert "brand_in_subdomain" in by_host["paypal.verify.example.net"]
    assert "url_shortener" in by_host["bit.ly"]
    assert by_host["www.example.com"] == set()


def test_report_without_indicators_has_no_severity():
    assert analyze_email_urls("https://www.example.com/news").highest_severity is None


def test_module_never_uses_network_libraries():
    source = Path(ti.__file__).read_text(encoding="utf-8")
    for forbidden in ("socket", "requests", "urlopen", "http.client", "urllib.request", "httpx"):
        assert forbidden not in source, forbidden
