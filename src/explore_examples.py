"""Affiche quelques extraits tronqués par source et label (lecture seule)."""

import pandas as pd

PROCESSED_PATH = "data/processed/emails_clean.parquet"
PER_GROUP = {1: 4, 0: 2}
MAX_CHARS = 200


def main() -> None:
    df = pd.read_parquet(PROCESSED_PATH)
    for source in sorted(df["source"].unique()):
        for label in (1, 0):
            group = df[(df["source"] == source) & (df["label"] == label)]
            sample = group.sample(PER_GROUP[label], random_state=42)
            print(f"\n===== {source} | label {label} =====")
            for text in sample["text"]:
                print("-", text[:MAX_CHARS].replace("\n", " "))


if __name__ == "__main__":
    main()