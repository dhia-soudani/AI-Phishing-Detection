"""Entraînement du pipeline TF-IDF + Logistic Regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.preprocessing import dedupe_texts, strip_tokens

PROCESSED_PATH = Path("data/processed/emails_clean.parquet")
MODEL_PATH = Path("models/phishing_pipeline.joblib")
META_PATH = Path("models/model_metadata.json")
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_NAMES = ["legitimate (0)", "suspicious (1)"]


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=200_000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def load_data(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez d'abord : python -m src.preprocessing"
        )
    return pd.read_parquet(path)

def load_training_data(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Données d'entraînement : jetons retirés, puis dédoublonnage (avant tout split)."""
    df = load_data(path).copy()
    df["text"] = df["text"].map(strip_tokens)
    return dedupe_texts(df[df["text"] != ""])


def evaluate(pipeline: Pipeline, x_test, y_test) -> None:
    predictions = pipeline.predict(x_test)
    print(classification_report(y_test, predictions, target_names=TARGET_NAMES, digits=3))


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split 80/20 stratifié sur source + label, reproductible."""
    strata = df["source"].astype(str) + "_" + df["label"].astype(str)
    return train_test_split(
        df, test_size=TEST_SIZE, stratify=strata, random_state=RANDOM_STATE
    )


def run_stratified(df: pd.DataFrame) -> None:
    train_df, test_df = stratified_split(df)
    x_train, y_train = train_df["text"], train_df["label"]
    x_test, y_test = test_df["text"], test_df["label"]
    print(f"Entraînement : {len(x_train)} emails | Test : {len(x_test)} emails")

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    print("\n=== Évaluation : split stratifié (aléatoire) ===")
    evaluate(pipeline, x_test, y_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    metadata = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_train": len(x_train),
        "n_test": len(x_test),
        "sklearn_version": sklearn.__version__,
        "texte préparé par src.preprocessing.prepare_text": "texte normalisé par src.preprocessing.normalize_text",
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nModèle sauvegardé : {MODEL_PATH}")


def run_source_holdout(df: pd.DataFrame, holdout: str) -> None:
    sources = sorted(df["source"].unique())
    if holdout not in sources:
        raise ValueError(f"Source inconnue '{holdout}'. Choix : {sources}")
    train = df[df["source"] != holdout]
    test = df[df["source"] == holdout]
    train_sources = sorted(set(sources) - {holdout})
    print(f"Entraînement sur {train_sources} : {len(train)} emails")
    print(f"Test sur {holdout} : {len(test)} emails")
    pipeline = build_pipeline()
    pipeline.fit(train["text"], train["label"])
    print(f"\n=== Évaluation : source retenue = {holdout} (rien n'est sauvegardé) ===")
    evaluate(pipeline, test["text"], test["label"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--holdout",
        help="Source à garder pour le test (ex. trec7). Sans cette option : split stratifié + sauvegarde.",
    )
    args = parser.parse_args()
    df = load_training_data()
    if args.holdout:
        run_source_holdout(df, args.holdout)
    else:
        run_stratified(df)


if __name__ == "__main__":
    main()