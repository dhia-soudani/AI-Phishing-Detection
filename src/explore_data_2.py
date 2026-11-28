"""Exploration, partie 2 : doublons, fuites potentielles et nature du label 1."""

from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
COLUMNS = ["subject", "body", "source", "label"]
KEYWORDS = [
    "password",
    "verify",
    "account",
    "bank",
    "paypal",
    "login",
    "click here",
    "suspended",
    "confirm",
    "urgent",
]


def normalize(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def main() -> None:
    pd.set_option("display.width", 120)
    df = pd.read_parquet(DATA_PATH, columns=COLUMNS)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df[["subject", "body"]] = df[["subject", "body"]].fillna("")
    df["text"] = normalize(df["subject"] + " " + df["body"])
    df["key"] = pd.util.hash_pandas_object(df["text"], index=False)

    total = len(df)
    print("=== Textes vides après normalisation ===")
    print((df["text"] == "").sum())

    extra = df.duplicated("key").sum()
    print("\n=== Doublons exacts (subject + body normalisés) ===")
    print(f"copies en trop : {extra} sur {total} ({extra / total:.1%})")

    print("\ncopies en trop par source et label :")
    print(df[df.duplicated("key")].groupby(["source", "label"]).size())

    groups = df.groupby("key")
    n_labels = groups["label"].nunique()
    n_sources = groups["source"].nunique()

    print("\n=== Groupes de doublons à labels contradictoires ===")
    print(
        (n_labels > 1).sum(),
        "groupes,",
        df["key"].isin(n_labels[n_labels > 1].index).sum(),
        "emails concernés",
    )

    print("\n=== Groupes présents dans plusieurs sources ===")
    print(
        (n_sources > 1).sum(),
        "groupes,",
        df["key"].isin(n_sources[n_sources > 1].index).sum(),
        "emails concernés",
    )

    print("\n=== Part des emails contenant chaque mot (par label) ===")
    rates = pd.DataFrame(
        {
            kw: df["text"].str.contains(kw, regex=False).groupby(df["label"]).mean()
            for kw in KEYWORDS
        }
    ).T.round(3)
    print(rates)

    print("\n=== Longueur médiane du texte (caractères) par source et label ===")
    lengths = df["text"].str.len()
    print(lengths.groupby([df["source"], df["label"]]).median())


if __name__ == "__main__":
    main()
