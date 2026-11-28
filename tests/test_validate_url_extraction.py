import pandas as pd

from src.validate_url_extraction import baseline_urls, compare_row, run


def test_baseline_keeps_only_web_links_and_strips_quotes():
    text = 'http://a.example.com/x" mailto:me@example.com www.example.org/p, ftp://example.net/f'
    assert baseline_urls(text) == {"http://a.example.com/x", "www.example.org/p"}


def test_compare_row_agrees_on_simple_input():
    expected, extracted, capped = compare_row("http://a.example.com/x http://b.example.org/y")
    assert expected == extracted
    assert capped is False


def test_run_counts_rows_without_crashing_on_malformed_links():
    df = pd.DataFrame(
        {
            "urls": ["http://a.example.com/x", "http://[abc/x http://example.com:99999/", "mailto:me@example.com"],
            "label": [0.0, 1.0, 1.0],
        }
    )
    result = run(df)
    assert result["stats"]["rows"] == 3
    assert result["stats"]["rows_exact_match"] >= 1
    assert result["scheme_miss"]["mailto"] == 1
