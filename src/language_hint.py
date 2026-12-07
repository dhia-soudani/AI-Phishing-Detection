"""Language hint: spot text that is probably French, Spanish or German.

Deliberately simple method, with no dependency: the share of function words (le, la, des, de, und,
el...) specific to each language. English text contains very few of them. The thresholds are not
written by hand: they are measured on the dataset by `src.measure_coverage` (99.5th percentile of
English emails) and stored in `models/guardrail.json`. This hint is only used to REFUSE to score
a text that the model (English only) does not understand; it does not identify every language.

Status: measured but NOT adopted (French detection below the pre-declared 80% criterion).
"""
from __future__ import annotations

import re

from src.preprocessing import prepare_text

LANGUAGE_NAMES = {"fr": "French", "es": "Spanish", "de": "German"}

STOPWORDS: dict[str, frozenset[str]] = {
    "fr": frozenset(
        "le la les des du de et est une un pour dans que qui vous nous pas sur avec au aux ce cette ces "
        "votre vos notre sont ont ne se je il elle ils mais comme tout fait être".split()
    ),
    "es": frozenset(
        "el la los las de del y en que es un una por para con se su sus al lo como pero está son este esta "
        "usted ustedes nuestro más".split()
    ),
    "de": frozenset(
        "der die das und ist nicht ein eine zu den mit für auf von sie wir ich sich auch dem im werden bei "
        "aus nach wie oder aber wenn".split()
    ),
}

_WORD_RE = re.compile(r"[^\W\d_]+")


def words_of(text) -> list[str]:
    """Words (letters only) of the prepared text: links masked, lowercase."""
    return _WORD_RE.findall(prepare_text(text))


def stopword_ratios(text) -> dict[str, float]:
    """Share of the text's words that are function words of each language (0 if the text has no word)."""
    words = words_of(text)
    if not words:
        return {lang: 0.0 for lang in STOPWORDS}
    return {lang: sum(word in vocabulary for word in words) / len(words) for lang, vocabulary in STOPWORDS.items()}


def detect_language_hint(text, thresholds: dict[str, float] | None) -> str | None:
    """Return "fr", "es" or "de" if the function-word share reaches the language's threshold, else None.

    If several languages exceed their threshold, the one exceeding it the most wins.
    """
    if not thresholds:
        return None
    ratios = stopword_ratios(text)
    best, best_margin = None, 1.0
    for lang, ratio in ratios.items():
        threshold = thresholds.get(lang)
        if threshold and ratio >= threshold and ratio / threshold >= best_margin:
            best, best_margin = lang, ratio / threshold
    return best
