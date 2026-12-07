"""Formatting of analysis results for the dashboard (no Streamlit imports: fully testable).

The dashboard only renders these elements and contains no business logic.
"""
from __future__ import annotations

import html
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
from src.threat_intelligence import SEVERITY_RANK, EmailUrlReport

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

DECISION_THRESHOLD = 0.5
MAX_TITLE_CHARS = 70
MAX_URL_CHARS = 200

_SEVERITY_LABELS: dict[str, str] = {
    "info": "info",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

CSS = (
    ".pd-hero{padding:1rem 1.25rem;border:1px solid #d0d7de;border-radius:8px;margin-bottom:0.75rem}"
    ".pd-hero h1{margin:0 0 0.25rem 0;font-size:1.5rem}"
    ".pd-hero p{margin:0;opacity:0.85}"
    ".pd-notice,.pd-note,.pd-summary{padding:0.65rem 0.9rem;border-radius:6px;border:1px solid #d0d7de;margin:0.5rem 0}"
    ".pd-verdict{padding:0.8rem 1rem;border-radius:8px;border:1px solid #d0d7de;margin:0.5rem 0}"
    ".pd-tone-alert{border-color:#cf222e;background:rgba(207,34,46,0.08)}"
    ".pd-tone-caution{border-color:#9a6700;background:rgba(154,103,0,0.08)}"
    ".pd-tone-calm{border-color:#1f883d;background:rgba(31,136,61,0.08)}"
    ".pd-tone-neutral{border-color:#6e7781;background:rgba(110,119,129,0.08)}"
    ".pd-card{padding:0.8rem 1rem;border:1px solid #d0d7de;border-radius:8px;margin:0.4rem 0}"
    ".pd-bar-wrap{position:relative;height:10px;background:#e5e7eb;border-radius:5px;margin:0.4rem 0;overflow:visible}"
    ".pd-fill{height:100%;background:#0969da;border-radius:5px}"
    ".pd-tick{position:absolute;top:-3px;bottom:-3px;width:2px;background:#111827}"
    ".pd-tick-labels{display:flex;justify-content:space-between;font-size:0.8rem;opacity:0.8}"
    ".pd-term-row{display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin:0.3rem 0}"
    ".pd-term-bar-wrap{width:110px;height:8px;background:#e5e7eb;border-radius:4px;overflow:hidden}"
    ".pd-term-fill{height:100%;border-radius:4px}"
    ".pd-term-suspicious{background:#cf222e}"
    ".pd-term-legitimate{background:#0969da}"
    ".pd-sev{display:inline-block;padding:0.1rem 0.45rem;border-radius:4px;font-size:0.75rem;font-weight:600;border:1px solid #d0d7de}"
    ".pd-sev-high{border-color:#cf222e;color:#cf222e}"
    ".pd-sev-medium{border-color:#9a6700;color:#9a6700}"
    ".pd-sev-low{border-color:#0969da;color:#0969da}"
    ".pd-sev-info{border-color:#57606a;color:#57606a}"
    ".pd-ind{padding:0.4rem 0.6rem;border-left:3px solid #d0d7de;margin:0.35rem 0}"
    ".pd-limits{margin:0.4rem 0;padding-left:1.25rem}"
)


@dataclass(frozen=True)
class Banner:
    kind: str  # "warning" or "info": never green, which could imply a safe email
    title: str
    detail: str
    tone: str = "neutral"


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
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _severity_label(severity: str) -> str:
    return _SEVERITY_LABELS.get(severity, severity)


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
        return Banner("info", "Empty input", analysis.status_message, "neutral")
    if analysis.status == STATUS_LANGUAGE:
        return Banner("warning", "Unsupported language", analysis.status_message, "caution")
    if analysis.status != STATUS_ANALYZED:
        return Banner("warning", "No score for this text", analysis.status_message, "caution")
    if analysis.label == LABEL_FLAGGED:
        return Banner(
            "warning",
            analysis.label,
            "The model spotted signals close to spam or phishing. This proves nothing: "
            "verify the sender through another channel and do not open any link in the message.",
            "alert",
        )
    return Banner(
        "info",
        analysis.label,
        "The model did not spot a signal. This is not a guarantee: a malicious email can slip through.",
        "calm",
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


def coverage_detail(analysis: EmailAnalysis) -> str:
    return f"{analysis.n_known_words} of {analysis.n_words} words recognized"


def coverage_text(analysis: EmailAnalysis) -> str:
    return f"{coverage_detail(analysis)} ({analysis.coverage:.0%})"


def constant_text(explanation: Explanation) -> str:
    return f"Model constant: {explanation.intercept:+.2f} (starting point, independent of the content)"


def term_rows(terms: tuple[TermContribution, ...]) -> list[dict]:
    return [{"Term": t.term, "Weight": f"{t.contribution:+.2f}"} for t in terms]


def explanation_scale(explanation: Explanation | None) -> float:
    if explanation is None:
        return 0.0
    values = [abs(t.contribution) for t in explanation.top_suspicious] + [
        abs(t.contribution) for t in explanation.top_legitimate
    ]
    return max(values, default=0.0)


def url_summary(report: EmailUrlReport) -> str:
    if not report.analyses:
        return "No link found. The absence of a link does not prove an email is legitimate."
    count = len(report.analyses)
    text = f"{count} link{'s' if count > 1 else ''} analyzed"
    if report.truncated:
        text += f" of {report.total_unique} (remaining links are not analyzed)"
    top = report.highest_severity
    if top:
        text += f"; most severe indicator: {_severity_label(top)}"
    else:
        text += "; no indicator"
    return text + ". A suspicious link is not automatically malicious."


def url_cards(report: EmailUrlReport) -> list[UrlCard]:
    """One card per link, most severe first (original order preserved on ties)."""
    cards = []
    for analysis in report.analyses:
        indicators = tuple(
            IndicatorView(
                i.id,
                i.severity,
                _severity_label(i.severity),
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
                severity_label=_severity_label(top) if top else "no indicator",
                indicators=indicators,
            )
        )
    cards.sort(key=lambda c: -SEVERITY_RANK[c.severity] if c.severity else 1)
    return cards


def hero_html(title: str, subtitle: str) -> str:
    t = html.escape(title, quote=True)
    s = html.escape(subtitle, quote=True)
    return f'<div class="pd-hero"><h1>{t}</h1><p>{s}</p></div>'


def notice_html(text: str) -> str:
    return f'<div class="pd-notice">{html.escape(text, quote=True)}</div>'


def note_html(text: str) -> str:
    return f'<div class="pd-note">{html.escape(text, quote=True)}</div>'


def verdict_html(banner: Banner) -> str:
    tone = html.escape(banner.tone, quote=True)
    title = html.escape(banner.title, quote=True)
    detail = html.escape(banner.detail, quote=True)
    return f'<div class="pd-verdict pd-tone-{tone}"><strong>{title}</strong><p>{detail}</p></div>'


def summary_html(text: str) -> str:
    return f'<div class="pd-summary">{html.escape(text, quote=True)}</div>'


def limits_html(limits: list[str] | tuple[str, ...]) -> str:
    items = "".join(f"<li>{html.escape(item, quote=True)}</li>" for item in limits)
    return f'<ul class="pd-limits">{items}</ul>'


def severity_chip_html(severity: str, text: str) -> str:
    sev = html.escape(severity, quote=True)
    label = html.escape(text, quote=True)
    return f'<span class="pd-sev pd-sev-{sev}">{label}</span>'


def score_card_html(analysis: EmailAnalysis) -> str:
    label = html.escape(score_text(analysis), quote=True)
    if analysis.score is None:
        return f'<div class="pd-card"><div>Score: <strong>{label}</strong></div></div>'
    pct = max(0.0, min(100.0, float(analysis.score) * 100.0))
    tick_pct = DECISION_THRESHOLD * 100.0
    return (
        f'<div class="pd-card">'
        f'<div>Score: <strong>{label}</strong></div>'
        f'<div class="pd-bar-wrap">'
        f'<div class="pd-fill" style="width:{pct:.1f}%"></div>'
        f'<div class="pd-tick" style="left:{tick_pct:.1f}%"></div>'
        f'</div>'
        f'<div class="pd-tick-labels"><span>0.0</span><span>{DECISION_THRESHOLD}</span><span>1.0</span></div>'
        f'</div>'
    )


def coverage_card_html(analysis: EmailAnalysis) -> str:
    detail = html.escape(coverage_detail(analysis), quote=True)
    pct = html.escape(f"{analysis.coverage:.0%}", quote=True)
    return (
        f'<div class="pd-card">'
        f'<div>Vocabulary coverage: <strong>{pct}</strong></div>'
        f'<p>{detail}</p>'
        f'</div>'
    )


def links_card_html(report: EmailUrlReport) -> str:
    if not report.analyses:
        return '<div class="pd-card">No link found.</div>'
    top = report.highest_severity
    if not top:
        return '<div class="pd-card">No indicator.</div>'
    chip = severity_chip_html(top, _severity_label(top))
    return f'<div class="pd-card">Most severe indicator: {chip}</div>'


def terms_block_html(
    title: str,
    terms: tuple[TermContribution, ...],
    kind: str,
    scale: float,
) -> str:
    t = html.escape(title, quote=True)
    k = html.escape(kind, quote=True)
    if not terms:
        return f'<div class="pd-card"><div><strong>{t}</strong></div><div>(no term)</div></div>'
    rows_html = []
    for item in terms:
        term_esc = html.escape(item.term, quote=True)
        weight_esc = html.escape(f"{item.contribution:+.2f}", quote=True)
        pct = (abs(item.contribution) / scale * 100.0) if scale > 0 else 0.0
        pct = max(0.0, min(100.0, pct))
        rows_html.append(
            f'<div class="pd-term-row">'
            f'<span>{term_esc}</span>'
            f'<div class="pd-term-bar-wrap"><div class="pd-term-fill pd-term-{k}" style="width:{pct:.1f}%"></div></div>'
            f'<span>{weight_esc}</span>'
            f'</div>'
        )
    return f'<div class="pd-card"><div><strong>{t}</strong></div>{"".join(rows_html)}</div>'


def indicators_html(card: UrlCard) -> str:
    if not card.indicators:
        return '<div class="pd-card">No indicator.</div>'
    parts = []
    for ind in card.indicators:
        chip = severity_chip_html(ind.severity, ind.severity_label)
        ind_id = html.escape(ind.id, quote=True)
        reason = html.escape(ind.reason, quote=True)
        caveat = html.escape(ind.caveat, quote=True)
        parts.append(
            f'<div class="pd-ind">{chip} <strong>{ind_id}</strong>: {reason} <span>Limit: {caveat}</span></div>'
        )
    return "".join(parts)