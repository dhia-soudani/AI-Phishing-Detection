"""Sonde : scores du modèle sur des emails synthétiques (illustration, pas un benchmark)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import prepare_text

SAMPLES_PATH = Path("data/synthetic/emails.json")
MODEL_PATH = Path("models/phishing_pipeline.joblib")
OUTPUT_PATH = Path("results/synthetic_check.csv")


def load_samples(path: Path = SAMPLES_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_samples(pipeline, samples: list[dict]) -> pd.DataFrame:
    texts = [prepare_text(f"{s['subject']} {s['body']}") for s in samples]
    scores = pipeline.predict_proba(texts)[:, 1]
    return pd.DataFrame(
        {
            "id": [s["id"] for s in samples],
            "category": [s["category"] for s in samples],
            "expected": [s["label"] for s in samples],
            "score": scores.round(3),
            "predicted": (scores >= 0.5).astype(int),
        }
    )


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} introuvable. Lancez : python -m src.train_model")
    pipeline = joblib.load(MODEL_PATH)
    result = score_samples(pipeline, load_samples())

    pd.set_option("display.width", 120)
    print(result.to_string(index=False))
    print("\nScore moyen par catégorie (score du modèle, non calibré) :")
    print(result.groupby("category")["score"].agg(["count", "mean", "min", "max"]).round(3))

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)
    print(f"\nÉcrit : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()