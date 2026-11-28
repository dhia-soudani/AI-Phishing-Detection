"""Exploration initiale du dataset MeAJOR : lecture seule, résultats agrégés."""

from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
COLUMNS = ["subject", "body", "source", "label", "language", "url_count"]


def main() -> None:
    pd.set_option("display.width", 120)
    df = pd.read_parquet(DATA_PATH, columns=COLUMNS)
    print("=== Taille ===")
    print(df.shape)
    print("\n=== Types ===")
    print(df.dtypes)
    print("\n=== Labels (NaN inclus) ===")
    print(df["label"].value_counts(dropna=False))
    print("\n=== Source x label (NaN inclus) ===")
    print(pd.crosstab(df["source"], df["label"], dropna=False))
    print("\n=== Valeurs manquantes ===")
    print(df[["subject", "body"]].isna().sum())
    empty_body = df["body"].fillna("").str.strip().eq("")
    print("\n=== Corps vides ou manquants ===")
    print(empty_body.sum())


if __name__ == "__main__":
    main()
