"""Analyse des erreurs : profils agrégés des FP/FN, extraits en option."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

PREDICTIONS_DIR = Path("data/processed")
SCENARIOS = ["stratified", "holdout_trec5", "holdout_trec6", "holdout_trec7"]
ORDER = ["TN", "FP", "FN", "TP"]
RANDOM_STATE = 42
MAX_CHARS = 200

MARKERS = {
    "html": r"</?(?:html|body|head|a|font|td|tr|table|div|span|img|br|p|b|center)\b[^>]*>",
    "tok_url": r"\btok_url\b",
    "tok_email_address": r"\btok_email_address\b",
    "tok_financial_info": r"\btok_financial_info\b",
    "tok_organization": r"\btok_organization\b",
    "tok_name": r"\btok_name\b",
}


def add_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la colonne 'outcome' : TN, FP, FN ou TP."""
    out = df.copy()
    out["outcome"] = np.select(
        [
            (out["label"] == 0) & (out["pred"] == 0),
            (out["label"] == 0) & (out["pred"] == 1),
            (out["label"] == 1) & (out["pred"] == 0),
        ],
        ["TN", "FP", "FN"],
        default="TP",
    )
    return out


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, group in df.groupby("outcome"):
        row = {"n": len(group), "median_chars": group["text"].str.len().median()}
        for marker, pattern in MARKERS.items():
            row[marker] = group["text"].str.contains(pattern, regex=True).mean()
        rows[name] = row
    return pd.DataFrame(rows).T.reindex(ORDER).dropna(how="all").round(3)


def distinctive_terms(a: pd.Series, b: pd.Series, top: int = 15) -> list[str]:
    """Mots présents bien plus souvent dans a que dans b (présence par email)."""
    if len(a) == 0 or len(b) == 0:
        return []
    vectorizer = CountVectorizer(binary=True, min_df=20, max_features=50_000)
    matrix = vectorizer.fit_transform(pd.concat([a, b]))
    freq_a = np.asarray(matrix[: len(a)].mean(axis=0)).ravel()
    freq_b = np.asarray(matrix[len(a):].mean(axis=0)).ravel()
    score = np.log((freq_a + 1e-3) / (freq_b + 1e-3))
    terms = np.array(vectorizer.get_feature_names_out())
    keep = freq_a >= 0.05  # ignore les mots trop rares dans le groupe étudié
    order = np.argsort(-score[keep])[:top]
    return list(terms[keep][order])


def show_examples(df: pd.DataFrame, outcome: str, count: int) -> None:
    group = df[df["outcome"] == outcome]
    sample = group.sample(min(count, len(group)), random_state=RANDOM_STATE)
    print(f"\n  Extraits {outcome} (tronqués à {MAX_CHARS} caractères) :")
    for text in sample["text"]:
        print("  -", text[:MAX_CHARS].replace("\n", " "))


def analyse(name: str, show: int) -> None:
    path = PREDICTIONS_DIR / f"predictions_{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez : python -m src.evaluate")
    df = add_outcome(pd.read_parquet(path))

    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    print(profile(df).to_string())
    by = {k: df.loc[df["outcome"] == k, "text"] for k in ORDER}
    print("\n  Mots distinguant les faux positifs des légitimes bien classés :")
    print("  ", ", ".join(distinctive_terms(by["FP"], by["TN"])))
    print("  Mots distinguant les faux négatifs des suspects bien détectés :")
    print("  ", ", ".join(distinctive_terms(by["FN"], by["TP"])))
    if show:
        show_examples(df, "FP", show)
        show_examples(df, "FN", show)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", type=int, default=0, help="N extraits FP et FN (contenu brut)")
    parser.add_argument("--scenario", choices=SCENARIOS, help="un seul scénario")
    args = parser.parse_args()
    for name in [args.scenario] if args.scenario else SCENARIOS:
        analyse(name, args.show)


if __name__ == "__main__":
    main()