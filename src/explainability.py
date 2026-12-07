"""Explainability: exact decomposition of a logistic regression score on TF-IDF.

For an email, the model's raw score is:

    raw score = intercept + sum, over each term of the email, of (TF-IDF weight x coefficient)

The contribution of each term to THIS email is therefore exact (not an estimate), and the sum of
the contributions plus the intercept gives back the model's score. This describes the model's
calculation, not the reality of the message: it is neither proof nor a causal explanation.

Contributions are expressed in the model's unit (log-odds): positive ones push toward
"suspicious", negative ones toward "legitimate".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.preprocessing import prepare_text

DEFAULT_TOP_N = 8

LIMITS = (
    "This explanation describes the model's calculation; it is neither proof nor a cause.",
    "A word that is not in the model's vocabulary has no effect on the score.",
    "A word and the word pair that contains it count separately: their effects add up.",
    "The model was trained on old English emails, mostly spam.",
    "A word can weigh heavily without being more frequent in one class: the model combines all words.",
)


@dataclass(frozen=True)
class TermContribution:
    term: str
    contribution: float


@dataclass(frozen=True)
class Explanation:
    intercept: float  # the model's starting point, independent of the content
    raw_score: float  # intercept + sum of contributions (log-odds)
    score: float  # sigmoid of the raw score: the "model score", not calibrated
    top_suspicious: tuple[TermContribution, ...]
    top_legitimate: tuple[TermContribution, ...]
    n_active_terms: int  # terms (words or pairs) of the email known to the model
    n_words: int  # words of the email after preparation
    n_known_words: int  # among them, those in the model's vocabulary
    coverage: float  # n_known_words / n_words (0 if there is no word)


def sigmoid(value: float) -> float:
    """Numerically stable sigmoid."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    z = math.exp(value)
    return z / (1.0 + z)


def _steps(pipeline):
    try:
        tfidf, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    except (AttributeError, KeyError) as error:
        raise ValueError("The model must be a Pipeline with 'tfidf' and 'clf' steps.") from error
    if list(clf.classes_) != [0, 1]:
        raise ValueError("Le classifieur doit avoir deux classes, 0 (legitimate) et 1 (suspicious).")
    return tfidf, clf


def term_contributions(pipeline, text) -> tuple[float, dict[str, float]]:
    """Renvoie (constante, {terme: contribution}) pour tous les termes connus de l'email.

    `text` is the raw text: it goes through `prepare_text`, as during training.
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
    """Return (words known to the vocabulary, total words) after preparing the text."""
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
    """Terms with the strongest coefficients: (toward suspicious, toward legitimate)."""
    tfidf, clf = _steps(pipeline)
    coefficients = clf.coef_[0]
    names = tfidf.get_feature_names_out()
    order = np.argsort(coefficients)
    legitimate = [(str(names[i]), float(coefficients[i])) for i in order[:n]]
    suspicious = [(str(names[i]), float(coefficients[i])) for i in order[::-1][:n]]
    return suspicious, legitimate


def format_explanation(explanation: Explanation) -> str:
    """Readable text for the terminal."""
    lines = [
        f"Model score: {explanation.score:.3f}  (not calibrated, not a probability)",
        f"Model constant: {explanation.intercept:+.2f}  (starting point, independent of the content)",
        f"Words recognized by the model: {explanation.n_known_words} of {explanation.n_words}"
        f"  ({explanation.coverage:.0%})",
        "",
        "Pushes toward \"suspicious\":",
    ]
    lines += [f"  {c.contribution:+.2f}  {c.term}" for c in explanation.top_suspicious] or ["  (no term)"]
    lines += ["", "Pushes toward \"legitimate\":"]
    lines += [f"  {c.contribution:+.2f}  {c.term}" for c in explanation.top_legitimate] or ["  (no term)"]
    return "\n".join(lines)
