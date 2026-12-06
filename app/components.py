"""Formatting of analysis results for the dashboard (no Streamlit imports: fully testable).

The dashboard only renders these elements and contains no business logic.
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
    "Triage aid, never a verdict. No link is opened, "
    "and pasted text is neither saved nor sent to any external service."
)

ENGLISH_NOTICE = (
    "This model was trained on English emails: it does not understand French or other languages. "
    "On non-English text, a score may still appear, but it has no meaning."
)

PRIVACY_NOTE = "Fictional examples: invented brands, reserved domains (example.com). No real email."

PERFORMANCE_CAPTION = "Random split overstates real-world performance."
RANDOM_SPLIT_SCORE = "0.975"
LEAVE_ONE_CORPUS_OUT_SCORES = "0.826 / 0.940 / 0.873"

MAX_TITLE_CHARS = 70
MAX_URL_CHARS = 200

_SEVERITY_LABELS_EN: dict[str, str] = {
    "info": "INFO",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
}


@dataclass(frozen=True)
class Banner:
    kind: str  # "warning" or "info": never green, which could imply a safe email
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
    """Make a link non-clickable (hxxp, [.]) for display, as analysts do."""
    url = re.sub(r"(?i)^(https?)", lambda m: "hxxp" + m.group(1)[4:].lower(), url)
    return url.replace(".", "[.]")


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _severity_label_en(severity: str) -> str:
    return _SEVERITY_LABELS_EN.get(severity, SEVERITY_LABELS_FR.get(severity, severity).upper())


def performance_rows() -> list[dict[str, str]]:
    return [
        {
            "Evaluation": "Random split",
            "Accuracy": RANDOM_SPLIT_SCORE,
            "Scope": "Overstates real-world generalization (risk of cross-corpus leakage)",
        },
        {
            "Evaluation": "Leave-one-corpus-out",
            "Accuracy": LEAVE_ONE_CORPUS_OUT_SCORES,
            "Scope": "Honest range (83% to 94%) on an unseen source corpus",
        },
    ]


def build_banner(analysis: EmailAnalysis) -> Banner:
    if analysis.status == STATUS_EMPTY:
        return Banner("info", "Empty input", analysis.status_message)
    if analysis.status == STATUS_LANGUAGE:
        return Banner("warning", "Unsupported language", analysis.status_message)
    if analysis.status != STATUS_ANALYZED:
        return Banner("warning", "No score for this text", analysis.status_message)
    if analysis.label == LABEL_FLAGGED:
        return Banner(
            "warning",
            analysis.label,
            "The model spotted signals close to spam or phishing. This proves nothing: "
            "verify the sender through another channel and do not open any link in the message.",
        )
    return Banner(
        "info",
        analysis.label,
        "The model did not spot a signal. This is not a guarantee: a malicious email can slip through.",
    )


def no_explanation_text(analysis: EmailAnalysis) -> str:
    """Message shown instead of an explanation when none is available."""
    if analysis.status == STATUS_EMPTY:
        return "Nothing to explain: the input field is empty."
    if analysis.status == STATUS_LANGUAGE:
        return "No explanation: the model only understands English."
    return "No explanation: the text cannot be read by the model."


def score_text(analysis: EmailAnalysis) -> str:
    return f"{analysis.score:.2f}" if analysis.score is not None else "not shown"


def coverage_text(analysis: EmailAnalysis) -> str:
    return f"{analysis.n_known_words} of {analysis.n_words} words recognized ({analysis.coverage:.0%})"


def constant_text(explanation: Explanation) -> str:
    return f"Model constant: {explanation.intercept:+.2f} (starting point, independent of the content)"


def term_rows(terms: tuple[TermContribution, ...]) -> list[dict]:
    return [{"Term": t.term, "Weight": f"{t.contribution:+.2f}"} for t in terms]


def url_summary(report: EmailUrlReport) -> str:
    if not report.analyses:
        return "No links detected. The absence of a link does not prove an email is legitimate."
    count = len(report.analyses)
    text = f"{count} link{'s' if count > 1 else ''} analyzed"
    if report.truncated:
        text += f" of {report.total_unique} (remaining links are not analyzed)"
    top = report.highest_severity
    if top:
        text += f"; most severe indicator: {_severity_label_en(top)}"
    else:
        text += "; no indicators"
    return text + ". A suspicious link is not automatically malicious."


def url_cards(report: EmailUrlReport) -> list[UrlCard]:
    """One card per link, most severe first (original order preserved on ties)."""
    cards = []
    for analysis in report.analyses:
        indicators = tuple(
            IndicatorView(
                i.id,
                i.severity,
                _severity_label_en(i.severity),
                i.reason,
                i.caveat,
            )
            for i in analysis.indicators
        )
        top = analysis.highest_severity
        cards.append(
            UrlCard(
                title=_shorten(defang(analysis.host or analysis.url), MAX_TITLE_CHARS),
                defanged_url=_shorten(defang(analysis.url), MAX_URL_CHARS),
                severity=top,
                severity_label=_severity_label_en(top) if top else "no indicators",
                indicators=indicators,
            )
        )
    cards.sort(key=lambda c: -SEVERITY_RANK[c.severity] if c.severity else 1)
    return cards
        )
    cards.sort(key=lambda c: -SEVERITY_RANK[c.severity] if c.severity else 1)
    return cards
