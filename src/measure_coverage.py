"""Measure vocabulary coverage on the dataset and set the guardrail thresholds.

Rule set BEFORE seeing the results (never tuned on the synthetic probe):
  - min_coverage = 1st percentile of coverage on TEST emails (not seen during training);
  - min_words    = max(3, 1st percentile of the word count on those same emails).
In other words: we only refuse to score a text that is more "unreadable" than 99% of the
dataset's emails.

The script also measures, FOR INFORMATION ONLY, what the guardrail does with English-only emails and
with emails containing no English (the "language" column, whose values look like "en", "en;en",
"ru", "tr;en"), as well as the share of English function words ("the", "and", "you"...) in each
group. These figures are NOT used to tune the thresholds. Limit: these emails may have been part
of the training data, so their coverage is probably overestimated.

Language hint (fr, es, de), rules set before seeing the results:
  - each language's threshold = 99.5th percentile of its function-word share on a first sample of
    English-only emails (floor of 0.05), never tuned on the probe or on any particular email;
  - false-alarm rate measured on a SECOND sample of English-only emails;
  - adopted only if French is detected in at least 80% of the dataset's French emails AND the
    false alarms stay at 2% or less (with at least 100 French emails and 500 English control
    emails). Otherwise the hint is not used by the application.

Writes: models/guardrail.json (small file, versioned).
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
    """Apply the rule fixed in advance: percentile 1 (coverage) and max(3, percentile 1) (words)."""
    min_words = max(3, int(np.floor(np.percentile(n_words, PERCENTILE))))
    min_coverage = round(float(np.percentile(coverage, PERCENTILE)), 3)
    return min_words, min_coverage


def refused_share(table: pd.DataFrame, min_words: int, min_coverage: float) -> float:
    """Share of texts the guardrail would refuse to score (same condition as predict.py)."""
    if table.empty:
        return 0.0
    refused = (table["n_words"] < min_words) | (table["coverage"] < min_coverage)
    return float(refused.mean())


def _language_parts(language: pd.Series) -> pd.Series:
    """List of languages detected per email ("en;en" -> ['en', 'en']); None if unknown."""

    def split(value):
        if not isinstance(value, str):
            return None
        parts = [p.strip() for p in value.lower().split(";") if p.strip()]
        return parts or None

    return language.map(split)


def english_only_mask(language: pd.Series) -> pd.Series:
    """True if every detected language is English ("en", "en;en", "en;en;en")."""
    return _language_parts(language).map(lambda p: p is not None and set(p) == {"en"}).astype(bool)


def non_english_mask(language: pd.Series) -> pd.Series:
    """True if none of the detected languages is English ("ru", "ja;zh"). "tr;en" is excluded."""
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
        f"  {name:<14s} n={info['n']:5d}  median coverage={info['median_coverage']:.2f}  "
        f"refused={info['refused']:.1%}  function words p5/median/p95="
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
    """Share of texts where the hint triggers (for `lang` if given, otherwise for any language)."""
    texts = list(texts)
    if not texts:
        return 0.0
    hits = 0
    for text in texts:
        found = detect_language_hint(text, thresholds)
        hits += (found == lang) if lang else (found is not None)
    return hits / len(texts)


def hint_adopted(fr_detection: float, false_alarm: float, n_french: int, n_english_eval: int) -> bool:
    """Adoption criterion fixed in advance, with minimum sample sizes so the measurement is meaningful."""
    if n_french < HINT_MIN_FRENCH_EMAILS or n_english_eval < HINT_MIN_ENGLISH_EVAL:
        return False
    return fr_detection >= HINT_MIN_DETECTION and false_alarm <= HINT_MAX_FALSE_ALARM


def join_texts(frame: pd.DataFrame) -> pd.Series:
    return (frame["subject"].fillna("") + " " + frame["body"].fillna("")).map(prepare_text)


def describe(values: pd.Series) -> str:
    q = np.percentile(values, [1, 5, 50])
    return f"p1={q[0]:.3f}  p5={q[1]:.3f}  median={q[2]:.3f}"


def main() -> None:
    from src.synthetic_check import load_samples
    from src.train_model import load_training_data, stratified_split

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python -m src.train_model")
    pipeline = joblib.load(MODEL_PATH)

    # 1. Test emails (not seen during training: same split as train_model)
    _, test_df = stratified_split(load_training_data())
    print(f"Test emails: {len(test_df)}")
    test_table = coverage_table(pipeline, test_df["text"])
    print("Coverage (test)        :", describe(test_table["coverage"]))
    print("Word count (test)      :", describe(test_table["n_words"]))
    for label in (0, 1):
        sub = test_table[test_df["label"].to_numpy() == label]
        print(f"  label {label}             : coverage {describe(sub['coverage'])}")

    min_words, min_coverage = choose_thresholds(test_table["n_words"], test_table["coverage"])
    print(f"\nThresholds chosen: min_words={min_words}  min_coverage={min_coverage}")
    print(f"Share of test emails refused: {refused_share(test_table, min_words, min_coverage):.2%}")

    print("\nShare refused by the guardrail, by label (test emails):")
    for label in (0, 1):
        sub = test_table[test_df["label"].to_numpy() == label]
        print(f"  label {label} : {refused_share(sub, min_words, min_coverage):.2%}")

    # 2. Information: languages (not used to tune the thresholds)
    raw = pd.read_parquet(RAW_PATH, columns=["subject", "body", "language"])
    print("\nDataset languages (number of emails):")
    print(raw["language"].value_counts(dropna=False).head(10).to_string())
    only_en, non_en = english_only_mask(raw["language"]), non_english_mask(raw["language"])
    print(f"\nEnglish only: {int(only_en.sum())} | no English: {int(non_en.sum())} | "
          f"mixed or unknown: {int((~only_en & ~non_en).sum())}")

    def texts_of(frame, n):
        sample = frame.sample(min(n, len(frame)), random_state=RANDOM_STATE)
        return (sample["subject"].fillna("") + " " + sample["body"].fillna("")).map(prepare_text)

    print("\nLanguage groups (samples; information only):")
    print(_line("English only", describe_group(pipeline, texts_of(raw[only_en], SAMPLE_SIZE), min_words, min_coverage)))
    print(_line("no English", describe_group(pipeline, texts_of(raw[non_en], SAMPLE_SIZE), min_words, min_coverage)))
    top = raw.loc[non_en, "language"].str.lower().value_counts().head(TOP_LANGUAGES).index
    for lang in top:
        frame = raw[raw["language"].str.lower() == lang]
        print(_line(f"language \"{lang}\"", describe_group(pipeline, texts_of(frame, PER_LANGUAGE), min_words, min_coverage)))
    print("(these emails may have been seen during training: coverage is probably overestimated)")

    # 3. Reference: the synthetic probe (never used to set the thresholds)
    print("\nSynthetic probe, for reference only:")
    samples = load_samples()
    probe = coverage_table(pipeline, [f"{s['subject']} {s['body']}" for s in samples])
    for sample, (_, row) in zip(samples, probe.iterrows()):
        refused = row["n_words"] < min_words or row["coverage"] < min_coverage
        print(f"  {sample['id']:9s} words={int(row['n_words']):3d}  coverage={row['coverage']:.2f}  "
              f"{'REFUSED' if refused else 'scored'}")

    # 4. Language hint (fr, es, de): thresholds on sample A, false alarms on sample B
    english = raw[only_en]
    sample_a = english.sample(min(SAMPLE_SIZE, len(english)), random_state=RANDOM_STATE)
    rest = english.drop(sample_a.index)
    sample_b = rest.sample(min(SAMPLE_SIZE, len(rest)), random_state=RANDOM_STATE + 1)
    thresholds = choose_language_thresholds([stopword_ratios(t) for t in join_texts(sample_a)])
    false_alarm = detection_share(join_texts(sample_b), thresholds)
    print("\nLanguage hint: thresholds (99.5th percentile of English emails, sample A):", thresholds)
    print(f"False alarms on English emails (sample B, {len(sample_b)} emails): {false_alarm:.2%}")
    detection = {}
    for lang in STOPWORDS:
        frame = raw[raw["language"].astype("string").str.lower() == lang]
        detection[lang] = detection_share(join_texts(frame), thresholds, lang) if len(frame) else None
        shown = "n/a" if detection[lang] is None else f"{detection[lang]:.1%}"
        print(f"  detection \"{lang}\": {shown} of {len(frame)} emails")
    n_french = int((raw["language"].astype("string").str.lower() == "fr").sum())
    adopted = hint_adopted(detection.get("fr") or 0.0, false_alarm, n_french, len(sample_b))
    print(f"Criterion (French >= {HINT_MIN_DETECTION:.0%} and false alarms <= {HINT_MAX_FALSE_ALARM:.0%}): "
          f"{'MET, hint adopted' if adopted else 'NOT met, hint not used'}")

    GUARDRAIL_PATH.write_text(
        json.dumps(
            {
                "min_words": min_words,
                "min_coverage": min_coverage,
                "rule": "1st percentile of coverage and of word count on test emails (min_words >= 3)",
                "n_test_emails": int(len(test_df)),
                "language_hint": {
                    "adopted": bool(adopted),
                    "thresholds": thresholds,
                    "rule": "99.5th percentile of function-word shares of English emails; adopted if French detection >= 80% and false alarms <= 2%",
                    "false_alarm_english": round(false_alarm, 4),
                    "detection": {k: (None if v is None else round(v, 4)) for k, v in detection.items()},
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nWritten: {GUARDRAIL_PATH}")


if __name__ == "__main__":
    main()
