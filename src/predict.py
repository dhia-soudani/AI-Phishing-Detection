"""Single entry point: analyze a pasted email (model + explanation + links).

`analyze_email(text)` returns ONE structured result. The dashboard only has to display it.

Principles:
- no copy of the email text is kept in the result, nothing is written to disk;
- no link is ever opened (static analysis);
- the model and the URL analysis remain two separate sources, never merged into one score;
- the model score is shown only if the text is readable by the model (guardrail).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib

from src.explainability import LIMITS, Explanation, explain_text, vocabulary_coverage
from src.language_hint import LANGUAGE_NAMES, detect_language_hint
from src.threat_intelligence import EmailUrlReport, analyze_email_urls

MODEL_PATH = Path("models/phishing_pipeline.joblib")
GUARDRAIL_PATH = Path("models/guardrail.json")

MAX_CHARS = 20_000
THRESHOLD = 0.5  # classification threshold on the model score; not tuned on the probe

LABEL_FLAGGED = "Suspicious (spam/phishing-like)"
LABEL_NOT_FLAGGED = "Not flagged by the model"

STATUS_ANALYZED = "analyzed"
STATUS_EMPTY = "empty"
STATUS_INSUFFICIENT = "insufficient_content"
STATUS_LANGUAGE = "unsupported_language"

LIMITS_ALL = LIMITS + (
    "The tool analyzes only the pasted text: no sender, no headers, no attachments.",
    "An email without a link escapes URL analysis; a suspicious link is not automatically malicious.",
    "The score is not a calibrated probability, and high vocabulary coverage "
    "does not guarantee it is reliable.",
    "\"Not flagged by the model\" does not mean the email is safe: this is a triage aid.",
)


@dataclass(frozen=True)
class Guardrail:
    min_words: int
    min_coverage: float
    source: str  # "measured" (models/guardrail.json file) or "provisional"
    # Language-hint thresholds (fr, es, de), present only if the measurement on the dataset validated it.
    language_thresholds: dict | None = field(default=None, compare=True)


PROVISIONAL_GUARDRAIL = Guardrail(min_words=5, min_coverage=0.5, source="provisional")


@dataclass(frozen=True)
class EmailAnalysis:
    status: str
    status_message: str
    label: str | None  # None if the email is empty or the content is insufficient
    score: float | None  # the "model score", not calibrated
    explanation: Explanation | None
    url_report: EmailUrlReport
    n_chars: int
    truncated: bool
    n_words: int
    n_known_words: int
    coverage: float
    guardrail: Guardrail
    warnings: tuple[str, ...]
    limits: tuple[str, ...] = LIMITS_ALL


def load_guardrail(path: Path = GUARDRAIL_PATH) -> Guardrail:
    """Guardrail thresholds measured on the dataset; provisional values if the file is missing."""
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
        raise FileNotFoundError(f"{path} not found. Run first: python -m src.train_model")
    return joblib.load(path)


def _fmt(number: int) -> str:
    """Integer with a thousands separator (20,000)."""
    return f"{number:,}"


def _empty_report() -> EmailUrlReport:
    return analyze_email_urls("")


def analyze_email(text, pipeline=None, guardrail: Guardrail | None = None, top_n: int = 8) -> EmailAnalysis:
    """Analyze a pasted email. Does not raise on empty or unusual input."""
    guardrail = guardrail or load_guardrail()
    warnings: list[str] = []
    if guardrail.source == "provisional":
        warnings.append(
            "Guardrail thresholds are provisional: run \"python -m src.measure_coverage\" to measure them on the dataset."
        )

    if not isinstance(text, str) or not text.strip():
        return EmailAnalysis(
            status=STATUS_EMPTY,
            status_message="No text to analyze: paste the content of an email.",
            label=None, score=None, explanation=None, url_report=_empty_report(),
            n_chars=0, truncated=False, n_words=0, n_known_words=0, coverage=0.0,
            guardrail=guardrail, warnings=tuple(warnings),
        )

    n_chars = len(text)
    truncated = n_chars > MAX_CHARS
    if truncated:
        text = text[:MAX_CHARS]
        warnings.append(
            f"Text truncated to the first {_fmt(MAX_CHARS)} characters ({_fmt(n_chars)} provided): "
            "the rest was not analyzed."
        )

    pipeline = pipeline if pipeline is not None else load_model()
    url_report = analyze_email_urls(text)  # always computed: links remain useful
    known, total = vocabulary_coverage(pipeline, text)
    coverage = known / total if total else 0.0

    language = detect_language_hint(text, guardrail.language_thresholds)
    if language:
        return EmailAnalysis(
            status=STATUS_LANGUAGE,
            status_message=(
                f"This text appears to be in {LANGUAGE_NAMES[language]}: the model only understands English, "
                "its score would be meaningless and is not shown. "
                "Link analysis remains available."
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
                f"Insufficient content or unsupported language: {known} words recognized out of {total} "
                f"({coverage:.0%}). The model score would not be meaningful, so it is not shown. "
                "Link analysis remains available."
            ),
            label=None, score=None, explanation=None, url_report=url_report,
            n_chars=n_chars, truncated=truncated, n_words=total, n_known_words=known, coverage=coverage,
            guardrail=guardrail, warnings=tuple(warnings),
        )

    explanation = explain_text(pipeline, text, top_n)
    label = LABEL_FLAGGED if explanation.score >= THRESHOLD else LABEL_NOT_FLAGGED
    return EmailAnalysis(
        status=STATUS_ANALYZED,
        status_message="Analysis complete. This is not a verdict: see the explanations and the limits.",
        label=label, score=explanation.score, explanation=explanation, url_report=url_report,
        n_chars=n_chars, truncated=truncated, n_words=total, n_known_words=known, coverage=coverage,
        guardrail=guardrail, warnings=tuple(warnings),
    )
