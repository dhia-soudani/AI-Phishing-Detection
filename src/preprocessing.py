"""Preprocessing: text normalization and cleaning of the MeAJOR dataset."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
PROCESSED_PATH = Path("data/processed/emails_clean.parquet")

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_WS_RE = re.compile(r"\s+")

# Dataset anonymization tokens (two spellings: [X] and <|X|>).
_KNOWN_TOKENS = {
    "PGP",
    "EMOJI",
    "SYMBOL",
    "SIMBOL",
    "NAME",
    "USERNAME",
    "INITIALS",
    "EMAIL_ADDRESS",
    "EMAIL",
    "EMAIL_SEPARATOR",
    "PHONE_NUMBER",
    "PHONE",
    "ADDRESS",
    "ORGANIZATION",
    "URL",
    "IP_ADDRESS",
    "FILE_PATH",
    "FILE_NAME",
    "FILE",
    "DATE",
    "TIME",
    "FINANCIAL_INFO",
    "PRODUCT",
    "REFERENCE_NUMBER",
}
_ALIASES = {"EMAIL": "EMAIL_ADDRESS", "PHONE": "PHONE_NUMBER", "SIMBOL": "SYMBOL"}
_ALT = "|".join(sorted(_KNOWN_TOKENS, key=len, reverse=True))
_TOKEN_RE = re.compile(rf"\[({_ALT})\]|<\|({_ALT})\|>")


def _canonical_token(match: re.Match) -> str:
    name = match.group(1) or match.group(2)
    name = _ALIASES.get(name, name)
    return f" tok_{name.lower()} "


def normalize_text(text) -> str:
    """Normalize a text: mask raw URLs/emails, unify tokens, lowercase."""
    if not isinstance(text, str):
        if text is None or pd.isna(text):
            return ""
        text = str(text)
    text = _URL_RE.sub("[URL]", text)
    text = _EMAIL_RE.sub("[EMAIL_ADDRESS]", text)
    text = _TOKEN_RE.sub(_canonical_token, text)
    text = text.lower()
    return _WS_RE.sub(" ", text).strip()


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules and return the columns text, label, source."""
    missing = {"subject", "body", "label", "source"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = df.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    out["text"] = (
        out["subject"].map(normalize_text) + " " + out["body"].map(normalize_text)
    ).str.strip()
    out = out[out["text"] != ""]
    # Identical texts with contradictory labels: ambiguous, all removed.
    ambiguous = out.groupby("text")["label"].transform("nunique") > 1
    out = out[~ambiguous]
    # Exact duplicates: keep the first occurrence, BEFORE any split.
    out = out.drop_duplicates(subset="text", keep="first")
    return out[["text", "label", "source"]].reset_index(drop=True)


def main() -> None:
    raw = pd.read_parquet(RAW_PATH, columns=["subject", "body", "source", "label"])
    clean = clean_dataset(raw)
    print(f"Raw rows     : {len(raw)}")
    print(f"Cleaned rows : {len(clean)} ({len(raw) - len(clean)} removed)")
    print("\nLabels:")
    print(clean["label"].value_counts())
    print("\nSource x label:")
    print(pd.crosstab(clean["source"], clean["label"]))
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(PROCESSED_PATH, index=False)
    print(f"\nFile written: {PROCESSED_PATH}")

_ANY_TOKEN_RE = re.compile(r"\btok_[a-z_]+\b")


def strip_tokens(text: str, keep: frozenset[str] = frozenset()) -> str:
    """Remove the tok_* tokens except those in `keep`."""

    def _replace(match: re.Match) -> str:
        return match.group(0) if match.group(0) in keep else " "

    return _WS_RE.sub(" ", _ANY_TOKEN_RE.sub(_replace, text)).strip()


if __name__ == "__main__":
    main()
def prepare_text(text) -> str:
    """Model input text: normalization, then removal of every tok_* token.

    Single function, used for training and by the application.
    """
    return strip_tokens(normalize_text(text))


def dedupe_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Remove ambiguous texts (contradictory labels), then exact duplicates."""
    ambiguous = df.groupby("text")["label"].transform("nunique") > 1
    return df[~ambiguous].drop_duplicates("text").reset_index(drop=True)