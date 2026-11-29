"""Indice de langue : repère un texte probablement en français, espagnol ou allemand.

Méthode volontairement simple, sans dépendance : la part de « mots-outils » (le, la, des, de, und, el...)
propres à chaque langue. Un texte anglais en contient très peu. Les seuils ne sont pas écrits à la
main : ils sont mesurés sur le dataset par `src.measure_coverage` (percentile 99,5 des emails anglais)
et enregistrés dans `models/guardrail.json`. Cet indice ne sert qu'à REFUSER de noter un texte que le
modèle (anglais seulement) ne comprend pas ; il n'identifie pas toutes les langues.
"""
from __future__ import annotations

import re

from src.preprocessing import prepare_text

LANGUAGE_NAMES_FR = {"fr": "français", "es": "espagnol", "de": "allemand"}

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
    """Mots (lettres seulement) du texte préparé : liens masqués, minuscules."""
    return _WORD_RE.findall(prepare_text(text))


def stopword_ratios(text) -> dict[str, float]:
    """Part des mots du texte qui sont des mots-outils de chaque langue (0 si le texte n'a aucun mot)."""
    words = words_of(text)
    if not words:
        return {lang: 0.0 for lang in STOPWORDS}
    return {lang: sum(word in vocabulary for word in words) / len(words) for lang, vocabulary in STOPWORDS.items()}


def detect_language_hint(text, thresholds: dict[str, float] | None) -> str | None:
    """Renvoie « fr », « es » ou « de » si la part de mots-outils atteint le seuil de la langue, sinon None.

    Si plusieurs langues dépassent leur seuil, celle qui le dépasse le plus l'emporte.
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
