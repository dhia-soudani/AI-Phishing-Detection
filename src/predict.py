"""Point d'entrée unique : analyse un email collé (modèle + explication + liens).

`analyze_email(texte)` renvoie UN résultat structuré. Le tableau de bord n'a plus qu'à l'afficher.

Principes :
- aucune copie du texte de l'email n'est conservée dans le résultat, rien n'est écrit sur disque ;
- aucun lien n'est ouvert (analyse statique) ;
- le modèle et l'analyse d'URLs restent deux sources séparées, jamais fusionnées en un score ;
- le score du modèle n'est affiché que si le texte est lisible par le modèle (garde-fou).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib

from src.explainability import LIMITS_FR, Explanation, explain_text, vocabulary_coverage
from src.language_hint import LANGUAGE_NAMES_FR, detect_language_hint
from src.threat_intelligence import EmailUrlReport, analyze_email_urls

MODEL_PATH = Path("models/phishing_pipeline.joblib")
GUARDRAIL_PATH = Path("models/guardrail.json")

MAX_CHARS = 20_000
THRESHOLD = 0.5  # seuil de classement du score du modèle ; non réglé sur la sonde

LABEL_FLAGGED = "Suspicious (spam/phishing-like)"
LABEL_NOT_FLAGGED = "Not flagged by the model"

STATUS_ANALYZED = "analyzed"
STATUS_EMPTY = "empty"
STATUS_INSUFFICIENT = "insufficient_content"
STATUS_LANGUAGE = "unsupported_language"

LIMITS_ALL_FR = LIMITS_FR + (
    "L'outil analyse seulement le texte collé : ni expéditeur, ni en-têtes, ni pièces jointes.",
    "Un email sans lien échappe à l'analyse d'URLs ; un lien suspect n'est pas automatiquement malveillant.",
    "Le score n'est pas une probabilité calibrée, et une couverture élevée du vocabulaire "
    "ne garantit pas sa fiabilité.",
    "« Not flagged by the model » ne veut pas dire que l'email est sûr : c'est une aide au triage.",
)


@dataclass(frozen=True)
class Guardrail:
    min_words: int
    min_coverage: float
    source: str  # "measured" (fichier models/guardrail.json) ou "provisional"
    # Seuils de l'indice de langue (fr, es, de), présents seulement si la mesure sur le dataset l'a validé.
    language_thresholds: dict | None = field(default=None, compare=True)


PROVISIONAL_GUARDRAIL = Guardrail(min_words=5, min_coverage=0.5, source="provisional")


@dataclass(frozen=True)
class EmailAnalysis:
    status: str
    status_message: str
    label: str | None  # None si l'email est vide ou si le contenu est insuffisant
    score: float | None  # « score du modèle », non calibré
    explanation: Explanation | None
    url_report: EmailUrlReport
    n_chars: int
    truncated: bool
    n_words: int
    n_known_words: int
    coverage: float
    guardrail: Guardrail
    warnings: tuple[str, ...]
    limits: tuple[str, ...] = LIMITS_ALL_FR


def load_guardrail(path: Path = GUARDRAIL_PATH) -> Guardrail:
    """Seuils du garde-fou mesurés sur le dataset ; valeurs provisoires si le fichier manque."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        guardrail = Guardrail(int(data["min_words"]), float(data["min_coverage"]), "measured")
    except (OSError, ValueError, KeyError, TypeError):
        return PROVISIONAL_GUARDRAIL
    try:
        hint = data.get("language_hint") or {}
        if hint.get("adopted") is True:
            thresholds = {str(k): float(v) for k, v in hint["thresholds"].items()}
            return Guardrail(guardrail.min_words, guardrail.min_coverage, "measured", thresholds)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return guardrail


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL_PATH)):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez d'abord : python -m src.train_model")
    return joblib.load(path)


def _fmt(number: int) -> str:
    """Entier avec espaces comme séparateur de milliers (20 000)."""
    return f"{number:,}".replace(",", " ")


def _empty_report() -> EmailUrlReport:
    return analyze_email_urls("")


def analyze_email(text, pipeline=None, guardrail: Guardrail | None = None, top_n: int = 8) -> EmailAnalysis:
    """Analyse un email collé. Ne lève pas d'exception sur une entrée vide ou inhabituelle."""
    guardrail = guardrail or load_guardrail()
    warnings: list[str] = []
    if guardrail.source == "provisional":
        warnings.append(
            "Seuils du garde-fou provisoires : lancez « python -m src.measure_coverage » pour les mesurer sur le dataset."
        )

    if not isinstance(text, str) or not text.strip():
        return EmailAnalysis(
            status=STATUS_EMPTY,
            status_message="Aucun texte à analyser : collez le contenu d'un email.",
            label=None, score=None, explanation=None, url_report=_empty_report(),
            n_chars=0, truncated=False, n_words=0, n_known_words=0, coverage=0.0,
            guardrail=guardrail, warnings=tuple(warnings),
        )

    n_chars = len(text)
    truncated = n_chars > MAX_CHARS
    if truncated:
        text = text[:MAX_CHARS]
        warnings.append(
            f"Texte tronqué aux {_fmt(MAX_CHARS)} premiers caractères ({_fmt(n_chars)} fournis) : "
            "le reste n'a pas été analysé."
        )

    pipeline = pipeline if pipeline is not None else load_model()
    url_report = analyze_email_urls(text)  # toujours calculée : les liens restent utiles
    known, total = vocabulary_coverage(pipeline, text)
    coverage = known / total if total else 0.0

    language = detect_language_hint(text, guardrail.language_thresholds)
    if language:
        return EmailAnalysis(
            status=STATUS_LANGUAGE,
            status_message=(
                f"Ce texte semble être en {LANGUAGE_NAMES_FR[language]} : le modèle ne comprend que l'anglais, "
                "son score n'aurait aucune signification et n'est pas affiché. "
                "L'analyse des liens reste disponible."
            ),
            label=None, score=None, explanation=None, url_report=url_report,
            n_chars=n_chars, truncated=truncated, n_words=total, n_known_words=known, coverage=coverage,
            guardrail=guardrail, warnings=tuple(warnings),
        )

    readable = total >= guardrail.min_words and coverage >= guardrail.min_coverage
    if not readable:
        return EmailAnalysis(
            status=STATUS_INSUFFICIENT,
            status_message=(
                f"Contenu insuffisant ou langue non prise en charge : {known} mots reconnus sur {total} "
                f"({coverage:.0%}). Le score du modèle ne serait pas significatif : il n'est pas affiché. "
                "L'analyse des liens reste disponible."
            ),
            label=None, score=None, explanation=None, url_report=url_report,
            n_chars=n_chars, truncated=truncated, n_words=total, n_known_words=known, coverage=coverage,
            guardrail=guardrail, warnings=tuple(warnings),
        )

    explanation = explain_text(pipeline, text, top_n)
    label = LABEL_FLAGGED if explanation.score >= THRESHOLD else LABEL_NOT_FLAGGED
    return EmailAnalysis(
        status=STATUS_ANALYZED,
        status_message="Analyse terminée. Ce n'est pas un verdict : consultez les explications et les limites.",
        label=label, score=explanation.score, explanation=explanation, url_report=url_report,
        n_chars=n_chars, truncated=truncated, n_words=total, n_known_words=known, coverage=coverage,
        guardrail=guardrail, warnings=tuple(warnings),
    )
