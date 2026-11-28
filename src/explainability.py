"""Explicabilité : décomposition exacte du score d'une régression logistique sur TF-IDF.

Pour un email, le score brut du modèle vaut :

    score brut = constante + somme, sur chaque terme de l'email, de (poids TF-IDF x coefficient)

La contribution de chaque terme à CET email est donc exacte (pas une estimation), et la somme
des contributions plus la constante redonne le score du modèle. Cela décrit le calcul du modèle,
pas la réalité du message : ce n'est ni une preuve ni une explication causale.

Les contributions sont exprimées dans l'unité du modèle (log-odds) : positives, elles poussent
vers « suspicious » ; négatives, vers « legitimate ».
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.preprocessing import prepare_text

DEFAULT_TOP_N = 8

LIMITS_FR = (
    "Cette explication décrit le calcul du modèle ; ce n'est ni une preuve, ni une cause.",
    "Un mot absent du vocabulaire du modèle n'a aucun effet sur le score.",
    "Un mot et la paire de mots qui le contient comptent séparément : leurs effets s'additionnent.",
    "Le modèle a été entraîné sur des emails anglais anciens, surtout du spam.",
    "Un mot peut peser fortement sans être plus fréquent dans une classe : le modèle combine tous les mots.",
)


@dataclass(frozen=True)
class TermContribution:
    term: str
    contribution: float


@dataclass(frozen=True)
class Explanation:
    intercept: float  # point de départ du modèle, indépendant du contenu
    raw_score: float  # constante + somme des contributions (log-odds)
    score: float  # sigmoïde du score brut : « score du modèle », non calibré
    top_suspicious: tuple[TermContribution, ...]
    top_legitimate: tuple[TermContribution, ...]
    n_active_terms: int  # termes (mots ou paires) de l'email connus du modèle
    n_words: int  # mots de l'email après préparation
    n_known_words: int  # parmi eux, ceux que le vocabulaire du modèle contient
    coverage: float  # n_known_words / n_words (0 si aucun mot)


def sigmoid(value: float) -> float:
    """Sigmoïde stable numériquement."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    z = math.exp(value)
    return z / (1.0 + z)


def _steps(pipeline):
    try:
        tfidf, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    except (AttributeError, KeyError) as error:
        raise ValueError("Le modèle doit être un Pipeline avec les étapes 'tfidf' et 'clf'.") from error
    if list(clf.classes_) != [0, 1]:
        raise ValueError("Le classifieur doit avoir deux classes, 0 (legitimate) et 1 (suspicious).")
    return tfidf, clf


def term_contributions(pipeline, text) -> tuple[float, dict[str, float]]:
    """Renvoie (constante, {terme: contribution}) pour tous les termes connus de l'email.

    `text` est le texte brut : il passe par `prepare_text`, comme à l'entraînement.
    """
    tfidf, clf = _steps(pipeline)
    row = tfidf.transform([prepare_text(text)])
    coefficients = clf.coef_[0]
    names = tfidf.get_feature_names_out()
    contributions = {
        str(names[index]): float(weight * coefficients[index])
        for index, weight in zip(row.indices, row.data)
    }
    return float(clf.intercept_[0]), contributions


def vocabulary_coverage(pipeline, text) -> tuple[int, int]:
    """Renvoie (mots connus du vocabulaire, mots au total) après préparation du texte."""
    tfidf, _ = _steps(pipeline)
    words = tfidf.build_tokenizer()(tfidf.build_preprocessor()(prepare_text(text)))
    known = sum(1 for word in words if word in tfidf.vocabulary_)
    return known, len(words)


def explain_text(pipeline, text, top_n: int = DEFAULT_TOP_N) -> Explanation:
    intercept, contributions = term_contributions(pipeline, text)
    raw_score = intercept + sum(contributions.values())

    positive = sorted(((t, c) for t, c in contributions.items() if c > 0), key=lambda tc: (-tc[1], tc[0]))
    negative = sorted(((t, c) for t, c in contributions.items() if c < 0), key=lambda tc: (tc[1], tc[0]))
    known, total = vocabulary_coverage(pipeline, text)

    return Explanation(
        intercept=intercept,
        raw_score=raw_score,
        score=sigmoid(raw_score),
        top_suspicious=tuple(TermContribution(t, c) for t, c in positive[:top_n]),
        top_legitimate=tuple(TermContribution(t, c) for t, c in negative[:top_n]),
        n_active_terms=len(contributions),
        n_words=total,
        n_known_words=known,
        coverage=known / total if total else 0.0,
    )


def top_global_terms(pipeline, n: int = 20) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Termes aux coefficients les plus forts : (vers suspicious, vers legitimate)."""
    tfidf, clf = _steps(pipeline)
    coefficients = clf.coef_[0]
    names = tfidf.get_feature_names_out()
    order = np.argsort(coefficients)
    legitimate = [(str(names[i]), float(coefficients[i])) for i in order[:n]]
    suspicious = [(str(names[i]), float(coefficients[i])) for i in order[::-1][:n]]
    return suspicious, legitimate


def format_explanation(explanation: Explanation) -> str:
    """Texte lisible pour le terminal."""
    lines = [
        f"Score du modèle : {explanation.score:.3f}  (non calibré, ce n'est pas une probabilité)",
        f"Constante du modèle : {explanation.intercept:+.2f}  (point de départ, indépendant du contenu)",
        f"Mots reconnus par le modèle : {explanation.n_known_words} sur {explanation.n_words}"
        f"  ({explanation.coverage:.0%})",
        "",
        "Pousse vers « suspicious » :",
    ]
    lines += [f"  {c.contribution:+.2f}  {c.term}" for c in explanation.top_suspicious] or ["  (aucun terme)"]
    lines += ["", "Pousse vers « legitimate » :"]
    lines += [f"  {c.contribution:+.2f}  {c.term}" for c in explanation.top_legitimate] or ["  (aucun terme)"]
    return "\n".join(lines)
