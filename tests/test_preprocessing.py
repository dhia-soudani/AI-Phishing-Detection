
import numpy as np
import pandas as pd

from src.preprocessing import (
    clean_dataset,
    dedupe_texts,
    normalize_text,
    prepare_text,
    strip_tokens,
)


def test_token_variants_are_unified():
    assert normalize_text("go to [URL] now") == normalize_text("go to <|URL|> now")
    assert normalize_text("<|EMAIL|>") == normalize_text("[EMAIL_ADDRESS]")


def test_unknown_brackets_are_left_alone():
    assert "tok_" not in normalize_text("[FWD] meeting notes")


def test_raw_url_is_masked():
    out = normalize_text("Click http://evil.example.com/login?id=1 now")
    assert "evil" not in out
    assert "tok_url" in out


def test_raw_email_is_masked():
    out = normalize_text("write to john.doe@example.com today")
    assert "john" not in out
    assert "tok_email_address" in out


def test_empty_and_missing_inputs():
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""
    assert normalize_text("   \n ") == ""


def test_case_and_whitespace():
    assert normalize_text("  HELLO\n\n World ") == "hello world"


def test_clean_dataset_applies_all_rules():
    df = pd.DataFrame(
        {
            "subject": ["Hi", "hi", None, "x", "", "same", "same"],
            "body": [
                "Hello [URL]",
                "hello <|URL|>",
                "Win money now",
                "y",
                "",
                "text",
                "text",
            ],
            "label": [0, 0, 1, np.nan, 0, 0, 1],
            "source": ["trec5", "trec6", "trec5", np.nan, "trec5", "trec5", "trec7"],
        }
    )
    out = clean_dataset(df)
    assert list(out.columns) == ["text", "label", "source"]
    assert sorted(out["text"]) == ["hi hello tok_url", "win money now"]
    assert out["label"].isin([0, 1]).all()
def test_strip_tokens_removes_all_by_default():
    assert strip_tokens("hello tok_name world tok_url") == "hello world"


def test_strip_tokens_can_keep_some():
    out = strip_tokens("hello tok_name world tok_url", keep=frozenset({"tok_url"}))
    assert out == "hello world tok_url"

def test_prepare_text_removes_all_tokens_and_raw_links():
    out = prepare_text("Visit http://evil.example.com now, John <|NAME|> [ORGANIZATION]")
    assert "tok_" not in out
    assert "evil" not in out
    assert "visit" in out


def test_prepare_text_is_the_same_for_both_token_spellings():
    assert prepare_text("[URL] hello") == prepare_text("<|URL|> hello") == "hello"


def test_prepare_text_is_idempotent():
    once = prepare_text("Click here: https://x.example.org/a?b=1 or mail me@example.com")
    assert prepare_text(once) == once


def test_dedupe_texts_removes_copies_and_ambiguous_texts():
    df = pd.DataFrame(
        {"text": ["a", "a", "b", "b", "c"], "label": [0, 0, 0, 1, 1]}
    )
    out = dedupe_texts(df)
    assert sorted(out["text"]) == ["a", "c"]