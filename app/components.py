"""Mise en forme des résultats pour le tableau de bord (aucun import Streamlit : tout est testable).

Le tableau de bord ne fait qu'afficher ces éléments : il ne contient aucune logique métier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.explainability import Explanation, TermContribution
from src.predict import (
    LABEL_FLAGGED,
    STATUS_ANALYZED,
    STATUS_EMPTY,
    STATUS_LANGUAGE,
    EmailAnalysis,
)
from src.threat_intelligence import SEVERITY_LABELS_FR, SEVERITY_RANK, EmailUrlReport

HEADER_CAPTION = (
    "Outil d'aide au triage, jamais un verdict. Aucun lien n'est ouvert, "
    "le texte collé n'est ni enregistré ni envoyé à un service externe."
)

ENGLISH_NOTICE = (
    "Ce modèle a été entraîné sur des emails en anglais : il ne comprend pas le français ni les autres langues. "
    "Sur un texte français, un score peut apparaître sans aucune signification."
)

PRIVACY_NOTE = "Exemples fictifs : marques inventées, domaines réservés (example.com). Aucun vrai email."

MAX_TITLE_CHARS = 70
MAX_URL_CHARS = 200


@dataclass(frozen=True)
class Banner:
    kind: str  # "warning" ou "info" : jamais de vert, qui laisserait croire à un email sûr
    title: str
    detail: str


@dataclass(frozen=True)
class IndicatorView:
    id: str
    severity: str
    severity_label: str
    reason: str
    caveat: str


@dataclass(frozen=True)
class UrlCard:
    title: str
    defanged_url: str
    severity: str | None
    severity_label: str
    indicators: tuple[IndicatorView, ...]


def defang(url: str) -> str:
    """Rend un lien non cliquable (hxxp, [.]) pour l'affichage, comme le font les analystes."""
    url = re.sub(r"(?i)^(https?)", lambda m: "hxxp" + m.group(1)[4:].lower(), url)
    return url.replace(".", "[.]")


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def build_banner(analysis: EmailAnalysis) -> Banner:
    if analysis.status == STATUS_EMPTY:
        return Banner("info", "Champ vide", analysis.status_message)
    if analysis.status == STATUS_LANGUAGE:
        return Banner("warning", "Langue non prise en charge", analysis.status_message)
    if analysis.status != STATUS_ANALYZED:
        return Banner("warning", "Pas de score pour ce texte", analysis.status_message)
    if analysis.label == LABEL_FLAGGED:
        return Banner(
            "warning",
            analysis.label,
            "Le modèle a repéré des signaux proches du spam ou du phishing. Cela ne prouve rien : "
            "vérifiez l'expéditeur par un autre canal et n'ouvrez aucun lien du message.",
        )
    return Banner(
        "info",
        analysis.label,
        "Le modèle n'a pas repéré de signal. Ce n'est pas une garantie : un email malveillant peut passer.",
    )


def no_explanation_text(analysis: EmailAnalysis) -> str:
    """Message affiché à la place de l'explication quand il n'y en a pas."""
    if analysis.status == STATUS_EMPTY:
        return "Rien à expliquer : le champ est vide."
    if analysis.status == STATUS_LANGUAGE:
        return "Pas d'explication : le modèle ne comprend que l'anglais."
    return "Pas d'explication : le texte n'est pas lisible par le modèle."


def score_text(analysis: EmailAnalysis) -> str:
    return f"{analysis.score:.2f}" if analysis.score is not None else "non affiché"


def coverage_text(analysis: EmailAnalysis) -> str:
    return f"{analysis.n_known_words} mots reconnus sur {analysis.n_words} ({analysis.coverage:.0%})"


def constant_text(explanation: Explanation) -> str:
    return f"Constante du modèle : {explanation.intercept:+.2f} (point de départ, indépendant du contenu)"


def term_rows(terms: tuple[TermContribution, ...]) -> list[dict]:
    return [{"Terme": t.term, "Poids": f"{t.contribution:+.2f}"} for t in terms]


def url_summary(report: EmailUrlReport) -> str:
    if not report.analyses:
        return "Aucun lien détecté. L'absence de lien ne prouve pas qu'un email est légitime."
    count = len(report.analyses)
    text = f"{count} lien{'s' if count > 1 else ''} analysé{'s' if count > 1 else ''}"
    if report.truncated:
        text += f" sur {report.total_unique} (les autres ne sont pas analysés)"
    top = report.highest_severity
    if top:
        text += f" ; indicateur le plus grave : {SEVERITY_LABELS_FR[top]}"
    else:
        text += " ; aucun indicateur"
    return text + ". Un lien suspect n'est pas automatiquement malveillant."


def url_cards(report: EmailUrlReport) -> list[UrlCard]:
    """Une carte par lien, les plus graves d'abord (ordre d'origine conservé à gravité égale)."""
    cards = []
    for analysis in report.analyses:
        indicators = tuple(
            IndicatorView(i.id, i.severity, SEVERITY_LABELS_FR[i.severity], i.reason, i.caveat)
            for i in analysis.indicators
        )
        top = analysis.highest_severity
        cards.append(
            UrlCard(
                title=_shorten(defang(analysis.host or analysis.url), MAX_TITLE_CHARS),
                defanged_url=_shorten(defang(analysis.url), MAX_URL_CHARS),
                severity=top,
                severity_label=SEVERITY_LABELS_FR[top] if top else "aucun indicateur",
                indicators=indicators,
            )
        )
    cards.sort(key=lambda c: -SEVERITY_RANK[c.severity] if c.severity else 1)
    return cards
