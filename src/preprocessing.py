"""Prétraitement : normalisation du texte et nettoyage du dataset MeAJOR."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
PROCESSED_PATH = Path("data/processed/emails_clean.parquet")

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_WS_RE = re.compile(r"\s+")

# Jetons d'anonymisation du dataset (deux écritures : [X] et <|X|>).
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
    """Normalise un texte : masque URLs/emails bruts, unifie les jetons, minuscules."""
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
    """Applique les règles de nettoyage et renvoie les colonnes text, label, source."""
    missing = {"subject", "body", "label", "source"} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    out = df.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    out["text"] = (
        out["subject"].map(normalize_text) + " " + out["body"].map(normalize_text)
    ).str.strip()
    out = out[out["text"] != ""]
    # Textes identiques avec labels contradictoires : ambigus, tous retirés.
    ambiguous = out.groupby("text")["label"].transform("nunique") > 1
    out = out[~ambiguous]
    # Doublons exacts : on garde la première occurrence, AVANT tout split.
    out = out.drop_duplicates(subset="text", keep="first")
    return out[["text", "label", "source"]].reset_index(drop=True)


def main() -> None:
    raw = pd.read_parquet(RAW_PATH, columns=["subject", "body", "source", "label"])
    clean = clean_dataset(raw)
    print(f"Lignes brutes   : {len(raw)}")
    print(f"Lignes nettoyées: {len(clean)} ({len(raw) - len(clean)} retirées)")
    print("\nLabels :")
    print(clean["label"].value_counts())
    print("\nSource x label :")
    print(pd.crosstab(clean["source"], clean["label"]))
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(PROCESSED_PATH, index=False)
    print(f"\nFichier écrit : {PROCESSED_PATH}")

_ANY_TOKEN_RE = re.compile(r"\btok_[a-z_]+\b")


def strip_tokens(text: str, keep: frozenset[str] = frozenset()) -> str:
    """Supprime les jetons tok_* sauf ceux de `keep`."""

    def _replace(match: re.Match) -> str:
        return match.group(0) if match.group(0) in keep else " "

    return _WS_RE.sub(" ", _ANY_TOKEN_RE.sub(_replace, text)).strip()


if __name__ == "__main__":
    main()
def prepare_text(text) -> str:
    """Texte d'entrée du modèle : normalisation, puis retrait de tous les jetons tok_*.

    Fonction unique, utilisée à l'entraînement et par l'application.
    """
    return strip_tokens(normalize_text(text))


def dedupe_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les textes ambigus (labels contradictoires), puis les doublons exacts."""
    ambiguous = df.groupby("text")["label"].transform("nunique") > 1
    return df[~ambiguous].drop_duplicates("text").reset_index(drop=True)