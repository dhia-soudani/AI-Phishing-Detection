"""Mesure la couverture du vocabulaire sur le dataset et fixe les seuils du garde-fou.

Règle posée AVANT de voir les résultats (jamais réglée sur la sonde synthétique) :
  - min_coverage = 1er percentile de la couverture sur les emails de TEST (non vus à l'entraînement) ;
  - min_words    = max(3, 1er percentile du nombre de mots sur ces mêmes emails).
Autrement dit : on ne refuse de noter qu'un texte plus « illisible » que 99 % des emails du dataset.

Le script mesure aussi, À TITRE D'INFORMATION, ce que le garde-fou fait des emails en anglais seul et
des emails sans anglais (colonne « language », dont les valeurs ressemblent à « en », « en;en »,
« ru », « tr;en »), ainsi que la part de mots-outils anglais (« the », « and », « you »...) dans chaque
groupe. Ces chiffres ne servent PAS à régler les seuils. Limite : ces emails ont pu faire partie
de l'entraînement, donc leur couverture est probablement surestimée.

Indice de langue (fr, es, de), règles posées avant de voir les résultats :
  - seuil de chaque langue = percentile 99,5 de sa part de mots-outils sur un premier échantillon d'emails
    en anglais seul (plancher de 0,05), jamais réglé sur la sonde ni sur un email particulier ;
  - taux de fausses alarmes mesuré sur un SECOND échantillon d'emails en anglais seul ;
  - adopté seulement si le français est détecté dans au moins 80 % des emails français du dataset ET si les
    fausses alarmes restent à 2 % ou moins (avec au moins 100 emails français et 500 emails anglais de
    contrôle). Sinon l'indice n'est pas utilisé par l'application.

Écrit : models/guardrail.json (petit fichier, versionné).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.explainability import vocabulary_coverage
from src.language_hint import STOPWORDS, detect_language_hint, stopword_ratios
from src.preprocessing import prepare_text

MODEL_PATH = Path("models/phishing_pipeline.joblib")
GUARDRAIL_PATH = Path("models/guardrail.json")
RAW_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
PERCENTILE = 1
SAMPLE_SIZE = 5000
HINT_PERCENTILE = 99.5
HINT_FLOOR = 0.05
HINT_MIN_DETECTION = 0.80
HINT_MAX_FALSE_ALARM = 0.02
HINT_MIN_FRENCH_EMAILS = 100
HINT_MIN_ENGLISH_EVAL = 500
PER_LANGUAGE = 500
TOP_LANGUAGES = 6
FUNCTION_WORDS = frozenset(
    "the and to of in is that it for you with on this be are as at have not your we or from by will can".split()
)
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


def _language_parts(language: pd.Series) -> pd.Series:
    """Liste des langues détectées par email (« en;en » -> ['en', 'en']) ; None si inconnue."""

    def split(value):
        if not isinstance(value, str):
            return None
        parts = [p.strip() for p in value.lower().split(";") if p.strip()]
        return parts or None

    return language.map(split)


def english_only_mask(language: pd.Series) -> pd.Series:
    """True si toutes les langues détectées sont l'anglais (« en », « en;en », « en;en;en »)."""
    return _language_parts(language).map(lambda p: p is not None and set(p) == {"en"}).astype(bool)


def non_english_mask(language: pd.Series) -> pd.Series:
    """True si aucune des langues détectées n'est l'anglais (« ru », « ja;zh »). « tr;en » est exclu."""
    return _language_parts(language).map(lambda p: p is not None and "en" not in p).astype(bool)


def function_word_ratio(pipeline, text) -> float:
    """Part des mots de l'email qui sont des mots-outils anglais courants (the, and, you...)."""
    tfidf = pipeline.named_steps["tfidf"]
    words = tfidf.build_tokenizer()(tfidf.build_preprocessor()(prepare_text(text)))
    return sum(word in FUNCTION_WORDS for word in words) / len(words) if words else 0.0


def describe_group(pipeline, texts, min_words: int, min_coverage: float) -> dict:
    """Couverture, refus du garde-fou et part de mots-outils pour un groupe de textes."""
    texts = list(texts)
    table = coverage_table(pipeline, texts)
    ratios = pd.Series([function_word_ratio(pipeline, t) for t in texts], dtype="float64")
    return {
        "n": len(texts),
        "median_coverage": float(table["coverage"].median()) if len(texts) else 0.0,
        "refused": refused_share(table, min_words, min_coverage),
        "median_function_words": float(ratios.median()) if len(texts) else 0.0,
        "p5_function_words": float(np.percentile(ratios, 5)) if len(texts) else 0.0,
        "p95_function_words": float(np.percentile(ratios, 95)) if len(texts) else 0.0,
    }


def _line(name: str, info: dict) -> str:
    return (
        f"  {name:<14s} n={info['n']:5d}  couverture médiane={info['median_coverage']:.2f}  "
        f"refusés={info['refused']:.1%}  mots-outils p5/méd./p95="
        f"{info['p5_function_words']:.2f}/{info['median_function_words']:.2f}/{info['p95_function_words']:.2f}"
    )


def choose_language_thresholds(ratio_rows: list[dict]) -> dict[str, float]:
    """Seuil par langue : percentile 99,5 des parts de mots-outils d'emails anglais (plancher 0,05)."""
    thresholds = {}
    for lang in STOPWORDS:
        values = [row[lang] for row in ratio_rows]
        thresholds[lang] = round(max(HINT_FLOOR, float(np.percentile(values, HINT_PERCENTILE))), 3)
    return thresholds


def detection_share(texts, thresholds: dict[str, float], lang: str | None = None) -> float:
    """Part des textes où l'indice se déclenche (pour `lang` si précisé, sinon pour n'importe quelle langue)."""
    texts = list(texts)
    if not texts:
        return 0.0
    hits = 0
    for text in texts:
        found = detect_language_hint(text, thresholds)
        hits += (found == lang) if lang else (found is not None)
    return hits / len(texts)


def hint_adopted(fr_detection: float, false_alarm: float, n_french: int, n_english_eval: int) -> bool:
    """Critère d'adoption fixé à l'avance, avec des effectifs minimaux pour que la mesure ait un sens."""
    if n_french < HINT_MIN_FRENCH_EMAILS or n_english_eval < HINT_MIN_ENGLISH_EVAL:
        return False
    return fr_detection >= HINT_MIN_DETECTION and false_alarm <= HINT_MAX_FALSE_ALARM


def join_texts(frame: pd.DataFrame) -> pd.Series:
    return (frame["subject"].fillna("") + " " + frame["body"].fillna("")).map(prepare_text)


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

    print("\nPart refusée par le garde-fou, selon le label (emails de test) :")
    for label in (0, 1):
        sub = test_table[test_df["label"].to_numpy() == label]
        print(f"  label {label} : {refused_share(sub, min_words, min_coverage):.2%}")

    # 2. Information : langues (non utilisées pour régler les seuils)
    raw = pd.read_parquet(RAW_PATH, columns=["subject", "body", "language"])
    print("\nLangues du dataset (nombre d'emails) :")
    print(raw["language"].value_counts(dropna=False).head(10).to_string())
    only_en, non_en = english_only_mask(raw["language"]), non_english_mask(raw["language"])
    print(f"\nAnglais seul : {int(only_en.sum())} | sans anglais : {int(non_en.sum())} | "
          f"mixtes ou inconnus : {int((~only_en & ~non_en).sum())}")

    def texts_of(frame, n):
        sample = frame.sample(min(n, len(frame)), random_state=RANDOM_STATE)
        return (sample["subject"].fillna("") + " " + sample["body"].fillna("")).map(prepare_text)

    print("\nGroupes de langues (échantillons ; information seulement) :")
    print(_line("anglais seul", describe_group(pipeline, texts_of(raw[only_en], SAMPLE_SIZE), min_words, min_coverage)))
    print(_line("sans anglais", describe_group(pipeline, texts_of(raw[non_en], SAMPLE_SIZE), min_words, min_coverage)))
    top = raw.loc[non_en, "language"].str.lower().value_counts().head(TOP_LANGUAGES).index
    for lang in top:
        frame = raw[raw["language"].str.lower() == lang]
        print(_line(f"langue « {lang} »", describe_group(pipeline, texts_of(frame, PER_LANGUAGE), min_words, min_coverage)))
    print("(ces emails ont pu être vus à l'entraînement : la couverture est probablement surestimée)")

    # 3. Référence : la sonde synthétique (jamais utilisée pour fixer les seuils)
    print("\nSonde synthétique, à titre de référence seulement :")
    samples = load_samples()
    probe = coverage_table(pipeline, [f"{s['subject']} {s['body']}" for s in samples])
    for sample, (_, row) in zip(samples, probe.iterrows()):
        refused = row["n_words"] < min_words or row["coverage"] < min_coverage
        print(f"  {sample['id']:9s} mots={int(row['n_words']):3d}  couverture={row['coverage']:.2f}  "
              f"{'REFUSÉ' if refused else 'noté'}")

    # 4. Indice de langue (fr, es, de) : seuils sur l'échantillon A, fausses alarmes sur l'échantillon B
    english = raw[only_en]
    sample_a = english.sample(min(SAMPLE_SIZE, len(english)), random_state=RANDOM_STATE)
    rest = english.drop(sample_a.index)
    sample_b = rest.sample(min(SAMPLE_SIZE, len(rest)), random_state=RANDOM_STATE + 1)
    thresholds = choose_language_thresholds([stopword_ratios(t) for t in join_texts(sample_a)])
    false_alarm = detection_share(join_texts(sample_b), thresholds)
    print("\nIndice de langue : seuils (percentile 99,5 des emails anglais, échantillon A) :", thresholds)
    print(f"Fausses alarmes sur des emails anglais (échantillon B, {len(sample_b)} emails) : {false_alarm:.2%}")
    detection = {}
    for lang in STOPWORDS:
        frame = raw[raw["language"].astype("string").str.lower() == lang]
        detection[lang] = detection_share(join_texts(frame), thresholds, lang) if len(frame) else None
        shown = "n/a" if detection[lang] is None else f"{detection[lang]:.1%}"
        print(f"  détection « {lang} » : {shown} de {len(frame)} emails")
    n_french = int((raw["language"].astype("string").str.lower() == "fr").sum())
    adopted = hint_adopted(detection.get("fr") or 0.0, false_alarm, n_french, len(sample_b))
    print(f"Critère (français >= {HINT_MIN_DETECTION:.0%} et fausses alarmes <= {HINT_MAX_FALSE_ALARM:.0%}) : "
          f"{'ATTEINT, indice adopté' if adopted else 'NON atteint, indice non utilisé'}")

    GUARDRAIL_PATH.write_text(
        json.dumps(
            {
                "min_words": min_words,
                "min_coverage": min_coverage,
                "rule": "percentile 1 de la couverture et du nombre de mots sur les emails de test (min_words >= 3)",
                "n_test_emails": int(len(test_df)),
                "language_hint": {
                    "adopted": bool(adopted),
                    "thresholds": thresholds,
                    "rule": "percentile 99,5 des parts de mots-outils d'emails anglais ; adopté si détection du français >= 80 % et fausses alarmes <= 2 %",
                    "false_alarm_english": round(false_alarm, 4),
                    "detection": {k: (None if v is None else round(v, 4)) for k, v in detection.items()},
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nÉcrit : {GUARDRAIL_PATH}")


if __name__ == "__main__":
    main()
