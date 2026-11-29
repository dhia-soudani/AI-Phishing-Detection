"""Mesure la couverture du vocabulaire sur le dataset et fixe les seuils du garde-fou.

Règle posée AVANT de voir les résultats (jamais réglée sur la sonde synthétique) :
  - min_coverage = 1er percentile de la couverture sur les emails de TEST (non vus à l'entraînement) ;
  - min_words    = max(3, 1er percentile du nombre de mots sur ces mêmes emails).
Autrement dit : on ne refuse de noter qu'un texte plus « illisible » que 99 % des emails du dataset.

Le script mesure aussi, À TITRE D'INFORMATION, la part d'emails d'autres langues que ce garde-fou
refuserait. Ce chiffre n'est pas utilisé pour régler les seuils. Limite : ces emails ont pu
faire partie de l'entraînement, donc leur couverture est probablement surestimée.

Écrit : models/guardrail.json (petit fichier, versionné).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.explainability import vocabulary_coverage

MODEL_PATH = Path("models/phishing_pipeline.joblib")
GUARDRAIL_PATH = Path("models/guardrail.json")
RAW_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
PERCENTILE = 1
FOREIGN_SAMPLE = 5000
RANDOM_STATE = 42


def coverage_table(pipeline, texts) -> pd.DataFrame:
    """Une ligne par texte : n_words, n_known, coverage."""
    rows = []
    for text in texts:
        known, total = vocabulary_coverage(pipeline, text)
        rows.append((total, known, known / total if total else 0.0))
    return pd.DataFrame(rows, columns=["n_words", "n_known", "coverage"])


def choose_thresholds(n_words, coverage) -> tuple[int, float]:
    """Applique la règle fixée à l'avance : percentile 1 (couverture) et max(3, percentile 1) (mots)."""
    min_words = max(3, int(np.floor(np.percentile(n_words, PERCENTILE))))
    min_coverage = round(float(np.percentile(coverage, PERCENTILE)), 3)
    return min_words, min_coverage


def refused_share(table: pd.DataFrame, min_words: int, min_coverage: float) -> float:
    """Part des textes que le garde-fou refuserait de noter (même condition que predict.py)."""
    if table.empty:
        return 0.0
    refused = (table["n_words"] < min_words) | (table["coverage"] < min_coverage)
    return float(refused.mean())


def describe(values: pd.Series) -> str:
    q = np.percentile(values, [1, 5, 50])
    return f"p1={q[0]:.3f}  p5={q[1]:.3f}  médiane={q[2]:.3f}"


def main() -> None:
    from src.synthetic_check import load_samples
    from src.train_model import load_training_data, stratified_split

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} introuvable. Lancez : python -m src.train_model")
    pipeline = joblib.load(MODEL_PATH)

    # 1. Emails de test (non vus à l'entraînement : même découpage que train_model)
    _, test_df = stratified_split(load_training_data())
    print(f"Emails de test : {len(test_df)}")
    test_table = coverage_table(pipeline, test_df["text"])
    print("Couverture (test)      :", describe(test_table["coverage"]))
    print("Nombre de mots (test)  :", describe(test_table["n_words"]))
    for label in (0, 1):
        sub = test_table[test_df["label"].to_numpy() == label]
        print(f"  label {label}             : couverture {describe(sub['coverage'])}")

    min_words, min_coverage = choose_thresholds(test_table["n_words"], test_table["coverage"])
    print(f"\nSeuils retenus : min_words={min_words}  min_coverage={min_coverage}")
    print(f"Part des emails de test refusés : {refused_share(test_table, min_words, min_coverage):.2%}")

    # 2. Information : emails d'autres langues (non utilisés pour régler les seuils)
    raw = pd.read_parquet(RAW_PATH, columns=["subject", "body", "language"])
    language = raw["language"].astype("string").str.lower()
    print("\nLangues du dataset (nombre d'emails) :")
    print(language.value_counts(dropna=False).head(10).to_string())
    foreign = raw[language.notna() & ~language.isin(["en", "english"])]
    if len(foreign):
        from src.preprocessing import prepare_text

        sample = foreign.sample(min(FOREIGN_SAMPLE, len(foreign)), random_state=RANDOM_STATE)
        texts = (sample["subject"].fillna("") + " " + sample["body"].fillna("")).map(prepare_text)
        table = coverage_table(pipeline, texts)
        print(f"\nEmails d'autres langues : {len(foreign)} (échantillon mesuré : {len(sample)})")
        print("Couverture (autres langues) :", describe(table["coverage"]))
        print(f"Part refusée par le garde-fou : {refused_share(table, min_words, min_coverage):.2%}")
        print("(information seulement ; ces emails ont pu être vus à l'entraînement)")
    else:
        print("\nAucun email d'une autre langue identifiable dans la colonne « language ».")

    # 3. Référence : la sonde synthétique (jamais utilisée pour fixer les seuils)
    print("\nSonde synthétique, à titre de référence seulement :")
    samples = load_samples()
    probe = coverage_table(pipeline, [f"{s['subject']} {s['body']}" for s in samples])
    for sample, (_, row) in zip(samples, probe.iterrows()):
        refused = row["n_words"] < min_words or row["coverage"] < min_coverage
        print(f"  {sample['id']:9s} mots={int(row['n_words']):3d}  couverture={row['coverage']:.2f}  "
              f"{'REFUSÉ' if refused else 'noté'}")

    GUARDRAIL_PATH.write_text(
        json.dumps(
            {
                "min_words": min_words,
                "min_coverage": min_coverage,
                "rule": "percentile 1 de la couverture et du nombre de mots sur les emails de test (min_words >= 3)",
                "n_test_emails": int(len(test_df)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nÉcrit : {GUARDRAIL_PATH}")


if __name__ == "__main__":
    main()
