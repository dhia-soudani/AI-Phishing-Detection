"""Formatting of analysis results for the dashboard (no Streamlit imports: fully testable).

The dashboard only renders these elements and contains no business logic.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime

from src.explainability import Explanation, TermContribution
from src.predict import (
    LABEL_FLAGGED,
    STATUS_ANALYZED,
    STATUS_EMPTY,
    STATUS_LANGUAGE,
    EmailAnalysis,
)
from src.threat_intelligence import SEVERITY_RANK, EmailUrlReport
from src.web_attack_indicators import CATEGORY_LABELS, CATEGORY_ORDER

HEADER_CAPTION = (
    "Triage aid, never a verdict. No link is ever opened, "
    "and pasted text is neither saved nor sent to any external service."
)

ENGLISH_NOTICE = (
    "This model was trained on English emails: it does not understand French or other languages. "
    "On non-English text, a score may still appear, but it has no meaning."
)

PRIVACY_NOTE = "Fictional examples: invented brands, reserved domains (example.com). No real email."

WEB_ATTACK_NOTE = (
    "Static pattern matching only: no link is opened and no website is tested. "
    "A match shows a shape that attacks use; it cannot prove that a site is vulnerable "
    "or that the email is an attack."
)

PERFORMANCE_CAPTION = "Random split overstates real-world performance."
RANDOM_SPLIT_SCORE = "0.975"
LEAVE_ONE_CORPUS_OUT_SCORES = "0.826 / 0.940 / 0.873"

DECISION_THRESHOLD = 0.5
HIGH_SIGNAL_THRESHOLD = 0.8
MAX_TITLE_CHARS = 70
MAX_URL_CHARS = 200
MAX_EMAIL_CHARS = 20_000
MAX_ACTIVITY = 5
MAX_INDICATORS = 5
USER_NAME = "Dhia"

_SEVERITY_LABELS: dict[str, str] = {
    "info": "info",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

# Status colours. No green on purpose for a model result: green could read as "safe".
_LEVEL_COLORS: dict[str, str] = {
    "high": "#EF4444",
    "medium": "#F59E0B",
    "low": "#60A5FA",
    "info": "#94A3B8",
}

_SVG = (
    '<svg viewBox="0 0 24 24" width="{s}" height="{s}" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{p}</svg>'
)
_ICON_PATHS = {
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>',
    "shield_check": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    "mail": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/>',
    "alert": '<path d="M12 3l10 18H2z"/><path d="M12 10v5"/><path d="M12 18h.01"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
}


def icon_svg(name: str, size: int = 20) -> str:
    return _SVG.format(s=int(size), p=_ICON_PATHS[name])


# Colour tokens: (light, dark). The sidebar stays navy in both modes.
_THEME: dict[str, tuple[str, str]] = {
    "bg": ("#F3F5F9", "#0A1226"),
    "card": ("#FFFFFF", "#121D38"),
    "border": ("#E3E8F0", "#24355E"),
    "text": ("#0F1B33", "#E6ECF8"),
    "text2": ("#3B4A6B", "#B4C0DB"),
    "muted": ("#5A6784", "#8B99B8"),
    "heading": ("#0B1B3A", "#FFFFFF"),
    "soft": ("#EEF1F6", "#1A2748"),
    "accent": ("#1D4ED8", "#3B82F6"),
    "accent-soft": ("#E8EEFD", "#14264F"),
    "red-soft": ("#FDECEC", "#3A1A20"),
    "green-soft": ("#E7F6EC", "#12301F"),
    "red-text": ("#B91C1C", "#FCA5A5"),
    "green-text": ("#166534", "#86EFAC"),
    "amber-text": ("#B45309", "#FCD34D"),
    "amber-soft": ("#FEF3C7", "#3A2C10"),
    "notice-bg": ("#EEF3FE", "#0F2250"),
    "notice-border": ("#D5E0FA", "#1E3A78"),
    "input": ("#FFFFFF", "#0E1830"),
    "input-border": ("#D5DCE8", "#2B3C66"),
    "alert-bg": ("#FEF2F2", "#2A1416"),
    "caution-bg": ("#FFFBEB", "#2A2112"),
    "calm-bg": ("#ECFDF5", "#10261C"),
    "panel": ("#0F2347", "#0B1730"),
    "sidebar": ("#0B1B3A", "#07122B"),
    "avatar": ("#0B1B3A", "#3B82F6"),
}

_RULES = (
    ".stApp{background-color:var(--bg);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:var(--text)}"
    ".block-container{padding-top:3.6rem;padding-bottom:2.4rem;max-width:1360px}"
    "[data-testid='stHeader']{background:transparent !important;height:2.6rem}"
    "[data-testid='stHeader'] *{color:var(--muted) !important}"
    "[data-testid='stDecoration']{display:none}"
    ".block-container h1,.block-container h2,.block-container h3{color:var(--heading)}"
    ".block-container [data-testid='stCaptionContainer'],.block-container [data-testid='stCaptionContainer'] *{color:var(--muted)}"
    ".block-container [data-testid='stWidgetLabel'] p,.block-container [data-testid='stWidgetLabel'] label{color:var(--text2)}"
    ".block-container [data-testid='stMetric'] *{color:var(--text)}"
    ".block-container [data-testid='stMarkdownContainer'] p{color:var(--text)}"
    ".block-container hr{border-color:var(--border)}"
    ".block-container [data-testid='stTable'] table{border-color:var(--border)}"
    ".block-container [data-testid='stTable'] th,.block-container [data-testid='stTable'] td{background:var(--card);color:var(--text);border-color:var(--border)}"
    ".block-container button[data-baseweb='tab'] p{color:var(--muted)}"
    ".block-container button[data-baseweb='tab'][aria-selected='true'] p{color:var(--accent);font-weight:600}"
    ".block-container [data-baseweb='tab-border']{background-color:var(--border)}"
    ".block-container [data-testid='stExpander']{background:var(--card);border:1px solid var(--border);border-radius:10px}"
    ".block-container [data-testid='stExpander'] summary,.block-container [data-testid='stExpander'] summary *{color:var(--text)}"
    ".block-container [data-testid='stCode'] pre,.block-container [data-testid='stCode'] code{background:var(--soft) !important;color:var(--text) !important}"
    ".block-container [data-baseweb='input'],.block-container [data-baseweb='base-input'],.block-container [data-baseweb='textarea']{background:var(--input) !important;border-color:var(--input-border) !important}"
    ".block-container [data-baseweb='input'] input{color:var(--text) !important;background:var(--input) !important}"
    ".block-container [data-testid='InputInstructions']{color:var(--muted) !important}"
    ".block-container [data-testid='stFileUploaderDropzone']{background:var(--soft);border-color:var(--input-border)}"
    ".block-container [data-testid='stFileUploaderDropzone'] *{color:var(--text2)}"
    "[data-testid='stSidebar']{background:var(--sidebar);border-right:1px solid rgba(255,255,255,0.06)}"
    "[data-testid='stSidebar'] *:not([data-baseweb='select']):not([data-baseweb='select'] *):not(.react-aria-ComboBox):not(.react-aria-ComboBox *){color:#E6ECF8}"
    "[data-testid='stSidebar'] .react-aria-ComboBox,[data-testid='stSidebar'] .react-aria-ComboBox *,[data-testid='stSidebar'] [data-baseweb='select'] *{color:#0F1B33}"
    "[data-testid='stSidebar'] .react-aria-ComboBox input::placeholder{color:#5A6784}"
    "[data-testid='stSidebar'] label,[data-testid='stSidebar'] .stCaption{color:#94A3C4 !important}"
    "[data-testid='stSidebar'] [role='radiogroup']{gap:0.2rem}"
    "[data-testid='stSidebar'] [role='radiogroup'] label{width:100%;padding:0.62rem 0.85rem;border-radius:8px;margin:0;cursor:pointer}"
    "[data-testid='stSidebar'] [role='radiogroup'] label > div:first-child{display:none}"
    "[data-testid='stSidebar'] [role='radiogroup'] label p{font-size:0.95rem;font-weight:500;color:#C7D2EA !important}"
    "[data-testid='stSidebar'] [role='radiogroup'] label:hover{background:rgba(255,255,255,0.06)}"
    "[data-testid='stSidebar'] [role='radiogroup'] label:has(input:checked){background:#1D4ED8}"
    "[data-testid='stSidebar'] [role='radiogroup'] label:has(input:checked) p{color:#FFFFFF !important;font-weight:600}"
    ".sm-brand{display:flex;align-items:center;gap:0.65rem;margin:0.2rem 0 1.3rem 0;color:#FFFFFF;font-weight:700;font-size:1.1rem;line-height:1.2}"
    ".sm-brand svg{color:#60A5FA;flex-shrink:0}"
    ".sm-stay{display:flex;align-items:center;gap:0.7rem;margin-top:1rem;padding:0.8rem 0.9rem;border-radius:10px;background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1)}"
    ".sm-stay svg{color:#60A5FA;flex-shrink:0}"
    ".sm-stay-title{font-weight:600;font-size:0.86rem;color:#FFFFFF}"
    ".sm-stay-sub{font-size:0.76rem;color:#94A3C4}"
    ".sm-topbar{display:flex;align-items:center;justify-content:flex-end;height:2.6rem}"
    ".st-key-search_query [data-baseweb='input'],.st-key-search_query [data-baseweb='base-input']{border-radius:10px !important}"
    ".sm-search-hit{background:var(--card);border:1px solid var(--border);border-left:4px solid #2563EB;border-radius:8px;padding:0.7rem 1rem;margin:0.4rem 0;font-size:0.88rem;line-height:1.45;color:var(--text2)}"
    ".sm-search-hit strong{display:block;color:var(--heading);margin-bottom:0.15rem}"
    ".sm-search-title{font-size:0.95rem;font-weight:700;color:var(--heading);margin:0.6rem 0 0.2rem 0}"
    ".sm-user{display:flex;align-items:center;gap:0.55rem;font-size:0.88rem;font-weight:600;color:var(--heading)}"
    ".sm-avatar{width:34px;height:34px;border-radius:999px;background:var(--avatar);color:#FFFFFF;font-weight:700;font-size:0.85rem;display:inline-flex;align-items:center;justify-content:center}"
    ".sm-page-head{display:flex;align-items:flex-start;justify-content:space-between;gap:1rem;margin:0.4rem 0 1rem 0}"
    ".block-container .sm-page-head h1{margin:0;padding:0;font-size:2rem;font-weight:700;letter-spacing:-0.02em;line-height:1.15;color:var(--heading)}"
    ".block-container .sm-page-head p{margin:0.35rem 0 0 0;font-size:0.95rem;line-height:1.5;color:var(--text2);max-width:70ch}"
    ".sm-status{display:inline-flex;align-items:center;gap:0.45rem;white-space:nowrap;padding:0.35rem 0.8rem;border-radius:999px;background:var(--green-soft);color:var(--green-text);font-size:0.8rem;font-weight:600}"
    ".sm-status-dot{width:8px;height:8px;border-radius:999px;background:#16A34A;display:inline-block}"
    ".sm-topics{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem;margin:0.4rem 0 1.2rem 0}"
    ".sm-topic{display:flex;gap:0.9rem;background:var(--card);border:1px solid var(--border);border-left-width:4px;border-radius:10px;padding:1rem 1.1rem}"
    ".sm-topic-blue{border-left-color:#2563EB}"
    ".sm-topic-red{border-left-color:#DC2626}"
    ".sm-topic-green{border-left-color:#16A34A}"
    ".sm-topic-icon{flex-shrink:0;width:44px;height:44px;border-radius:10px;display:flex;align-items:center;justify-content:center}"
    ".sm-topic-blue .sm-topic-icon{background:var(--accent-soft);color:var(--accent)}"
    ".sm-topic-red .sm-topic-icon{background:var(--red-soft);color:#EF4444}"
    ".sm-topic-green .sm-topic-icon{background:var(--green-soft);color:#16A34A}"
    ".block-container .sm-topic h3{margin:0 0 0.25rem 0;padding:0;font-size:1rem;font-weight:700;color:var(--heading)}"
    ".block-container .sm-topic p{margin:0;font-size:0.86rem;line-height:1.45;color:var(--text2)}"
    "div[data-testid='stVerticalBlockBorderWrapper']{background:var(--card);border:1px solid var(--border) !important;border-radius:12px}"
    ".sm-tool-title{display:flex;align-items:center;gap:0.5rem;font-size:1.1rem;font-weight:700;color:var(--heading);margin-bottom:0.4rem}"
    ".sm-tool-title svg{color:var(--accent)}"
    ".sm-results{background:var(--panel);border:1px solid rgba(255,255,255,0.08);border-radius:12px;padding:1.15rem 1.25rem;color:#E6ECF8;margin-bottom:1rem}"
    ".sm-results-title{font-size:1.05rem;font-weight:700;color:#FFFFFF;margin-bottom:0.9rem}"
    ".sm-results-top{display:flex;align-items:center;gap:1.1rem}"
    ".sm-ring{width:124px;height:124px;border-radius:50%;padding:10px;box-sizing:border-box;flex-shrink:0}"
    ".sm-ring-in{width:100%;height:100%;border-radius:50%;background:var(--panel);display:flex;flex-direction:column;align-items:center;justify-content:center}"
    ".sm-ring-value{font-size:1.7rem;font-weight:700;color:#FFFFFF;line-height:1}"
    ".sm-ring-label{font-size:0.7rem;color:#94A3C4;margin-top:0.25rem}"
    ".sm-badge{display:inline-block;padding:0.22rem 0.7rem;border-radius:6px;font-size:0.78rem;font-weight:700;color:#FFFFFF;margin-bottom:0.45rem}"
    ".sm-badge-high{background:#DC2626}"
    ".sm-badge-medium{background:#D97706}"
    ".sm-badge-low{background:#2563EB}"
    ".sm-badge-info{background:#64748B}"
    ".sm-result-label{font-size:1.15rem;font-weight:700;line-height:1.25}"
    ".sm-results-sub{font-size:0.78rem;color:#94A3C4;margin-top:0.2rem}"
    ".sm-results-sec{font-size:0.88rem;font-weight:700;color:#FFFFFF;margin:1rem 0 0.5rem 0;padding-top:0.85rem;border-top:1px solid rgba(255,255,255,0.12)}"
    ".sm-ind{display:flex;align-items:flex-start;gap:0.6rem;font-size:0.85rem;line-height:1.4;color:#DCE4F5;margin:0.4rem 0}"
    ".sm-dot{flex-shrink:0;width:9px;height:9px;border-radius:999px;margin-top:0.35rem}"
    ".sm-dot-high{background:#EF4444}"
    ".sm-dot-medium{background:#F59E0B}"
    ".sm-dot-low{background:#60A5FA}"
    ".sm-dot-info{background:#94A3B8}"
    ".sm-results-foot{margin-top:0.9rem;padding:0.7rem 0.8rem;border-radius:8px;background:rgba(255,255,255,0.06);font-size:0.8rem;line-height:1.45;color:#C7D2EA}"
    ".sm-activity{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1rem 1.2rem}"
    ".sm-activity-title{font-size:0.95rem;font-weight:700;color:var(--heading);margin-bottom:0.5rem}"
    ".sm-act-row{display:flex;align-items:center;gap:0.6rem;font-size:0.86rem;color:var(--text);padding:0.35rem 0;border-top:1px solid var(--soft)}"
    ".sm-act-row .sm-dot{margin-top:0}"
    ".sm-act-name{flex:1}"
    ".sm-act-time{font-size:0.78rem;color:var(--muted)}"
    ".sm-act-empty{font-size:0.85rem;color:var(--muted)}"
    ".pd-notice{padding:0.7rem 1rem;border-radius:8px;border:1px solid var(--notice-border);border-left:4px solid #2563EB;background:var(--notice-bg);color:var(--text);margin:0.5rem 0 1rem 0;font-size:0.88rem;line-height:1.45}"
    ".pd-note{padding:0.65rem 0.8rem;border-radius:8px;border:1px solid rgba(255,255,255,0.12);background:rgba(255,255,255,0.05);margin:0.6rem 0;font-size:0.78rem;line-height:1.45;color:#C7D2EA}"
    ".pd-summary{padding:0.8rem 1.05rem;border-radius:8px;border:1px solid var(--border);border-left:4px solid #2563EB;background:var(--card);color:var(--text);margin:0.65rem 0;font-size:0.9rem}"
    ".pd-verdict{padding:1rem 1.2rem;border-radius:10px;border:1px solid var(--border);background:var(--card);color:var(--text);margin:0.75rem 0}"
    ".pd-verdict strong{display:block;font-size:1.05rem;font-weight:700;margin-bottom:0.25rem}"
    ".block-container .pd-verdict p{margin:0;font-size:0.9rem;line-height:1.5;color:var(--text2)}"
    ".pd-tone-alert{border-left:4px solid #DC2626;background:var(--alert-bg)}"
    ".pd-tone-caution{border-left:4px solid #D97706;background:var(--caution-bg)}"
    ".pd-tone-calm{border-left:4px solid #059669;background:var(--calm-bg)}"
    ".pd-tone-neutral{border-left:4px solid #2563EB;background:var(--card)}"
    ".pd-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:1.05rem 1.2rem;margin:0.45rem 0;min-height:112px;color:var(--text)}"
    ".pd-card-label{font-size:0.78rem;font-weight:600;color:var(--muted);margin-bottom:0.3rem}"
    ".pd-card-value{font-size:1.3rem;font-weight:700;color:var(--text)}"
    ".block-container .pd-card p{margin:0.4rem 0 0 0;font-size:0.85rem;color:var(--muted)}"
    ".pd-bar-wrap{position:relative;height:7px;border-radius:999px;background:var(--border);margin:0.7rem 0 0.35rem 0;overflow:visible}"
    ".pd-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,#2563EB 0%,#EF4444 100%)}"
    ".pd-tick{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--text)}"
    ".pd-tick-labels{display:flex;justify-content:space-between;font-size:0.72rem;color:var(--muted)}"
    ".pd-term-row{display:flex;align-items:center;justify-content:space-between;gap:0.65rem;margin:0.45rem 0;padding-bottom:0.3rem;border-bottom:1px solid var(--soft)}"
    ".pd-term-name{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.82rem;min-width:98px;color:var(--text)}"
    ".pd-term-bar-wrap{flex:1;height:6px;border-radius:999px;background:var(--soft);overflow:hidden}"
    ".pd-term-fill{height:100%;border-radius:999px}"
    ".pd-term-suspicious{background:#EF4444}"
    ".pd-term-legitimate{background:#2563EB}"
    ".pd-term-val{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.8rem;color:var(--text2)}"
    ".pd-sev{display:inline-block;padding:0.14rem 0.55rem;border-radius:999px;font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.04em}"
    ".pd-sev-high{background:var(--red-soft);color:var(--red-text)}"
    ".pd-sev-medium{background:var(--amber-soft);color:var(--amber-text)}"
    ".pd-sev-low{background:var(--accent-soft);color:var(--accent)}"
    ".pd-sev-info{background:var(--soft);color:var(--text2)}"
    ".pd-cat{display:inline-block;padding:0.12rem 0.5rem;border-radius:6px;font-size:0.7rem;font-weight:700;letter-spacing:0.03em}"
    ".pd-cat-phishing{background:var(--accent-soft);color:var(--accent)}"
    ".pd-cat-xss{background:var(--amber-soft);color:var(--amber-text)}"
    ".pd-cat-csrf{background:var(--red-soft);color:var(--red-text)}"
    ".pd-ind{padding:0.65rem 0.85rem;border-radius:8px;background:var(--card);border:1px solid var(--border);color:var(--text);margin:0.45rem 0;font-size:0.88rem}"
    ".pd-limits{background:var(--card);border:1px solid var(--border);border-radius:10px;margin:0.5rem 0;padding:1rem 1.25rem 1rem 2rem;font-size:0.9rem;line-height:1.6;color:var(--text2)}"
    ".block-container .pd-limits li{color:var(--text2)}"
    ".pd-sheet{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem;margin:0.75rem 0 1.25rem 0}"
    ".pd-sheet-col{background:var(--card);border-radius:10px;padding:1.2rem 1.3rem;border:1px solid var(--border);border-top:4px solid #2563EB}"
    ".pd-sheet-col:nth-child(2){border-top-color:#DC2626}"
    ".pd-sheet-col:nth-child(3){border-top-color:#16A34A}"
    ".pd-sheet-num{display:inline-block;font-size:0.72rem;font-weight:700;letter-spacing:0.04em;padding:0.2rem 0.55rem;border-radius:6px;background:var(--accent-soft);color:var(--accent);margin-bottom:0.65rem}"
    ".pd-sheet-col:nth-child(2) .pd-sheet-num{background:var(--red-soft);color:var(--red-text)}"
    ".pd-sheet-col:nth-child(3) .pd-sheet-num{background:var(--green-soft);color:var(--green-text)}"
    ".block-container .pd-sheet-col h3{margin:0.1rem 0 0.5rem 0;font-size:1.08rem;font-weight:700;color:var(--heading)}"
    ".block-container .pd-sheet-col p{margin:0 0 0.5rem 0;font-size:0.86rem;line-height:1.5;color:var(--text2)}"
    ".pd-sheet-col ul{margin:0.35rem 0 0 0;padding-left:1.1rem;font-size:0.85rem;line-height:1.5}"
    ".block-container .pd-sheet-col li{margin:0.3rem 0;color:var(--text2)}"
    ".block-container .pd-sheet-col code{background:var(--soft);color:var(--text)}"
    ".sm-tips-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1.2rem 1.3rem}"
    ".sm-tips-title{font-size:1rem;font-weight:700;color:var(--heading);margin-bottom:0.75rem}"
    ".sm-tip-item{display:flex;align-items:flex-start;gap:0.55rem;font-size:0.86rem;line-height:1.45;color:var(--text2);margin-bottom:0.6rem}"
    ".sm-tip-check{color:#16A34A;font-weight:700}"
    ".stButton > button[kind='primary']{background:#1D4ED8;color:#FFFFFF;border:none;border-radius:8px;font-weight:600;padding:0.5rem 1.4rem}"
    ".stButton > button[kind='primary']:hover{background:#1E40AF;color:#FFFFFF}"
    ".stButton > button[kind='secondary']{background:var(--soft);color:var(--text);border:1px solid var(--border);border-radius:8px;font-weight:600;padding:0.5rem 1.15rem}"
    ".stButton > button[kind='secondary'] p{color:var(--text)}"
    ".stTextArea textarea{border-radius:8px !important;border:1px solid var(--input-border) !important;background:var(--input) !important;color:var(--text) !important;font-size:0.92rem !important}"
)


def build_css(dark: bool = False) -> str:
    """One-line stylesheet (no newline, no '<'): colour tokens first, then the rules."""
    index = 1 if dark else 0
    tokens = "".join(f"--{name}:{pair[index]};" for name, pair in _THEME.items())
    scheme = "dark" if dark else "light"
    return f":root{{{tokens}color-scheme:{scheme}}}" + _RULES


CSS = build_css(False)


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
    category: str = "phishing"


@dataclass(frozen=True)
class UrlCard:
    title: str
    defanged_url: str
    severity: str | None
    severity_label: str
    indicators: tuple[IndicatorView, ...]
    assessment: str = ""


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
        return Banner("info", "Empty field", analysis.status_message, "neutral")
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
    return "No explanation: the text is not readable by the model."


def score_text(analysis: EmailAnalysis) -> str:
    return f"{analysis.score:.2f}" if analysis.score is not None else "not shown"


def coverage_detail(analysis: EmailAnalysis) -> str:
    return f"{analysis.n_known_words} of {analysis.n_words} words recognized"


def coverage_text(analysis: EmailAnalysis) -> str:
    return f"{coverage_detail(analysis)} ({analysis.coverage:.0%})"


def constant_text(explanation: Explanation) -> str:
    return f"Model constant: {explanation.intercept:+.2f} (starting point, independent of the content)"


def term_rows(terms: tuple[TermContribution, ...]) -> list[dict]:
    return [{"Terme": t.term, "Poids": f"{t.contribution:+.2f}"} for t in terms]


def explanation_scale(explanation: Explanation | None) -> float:
    if explanation is None:
        return 0.0
    values = [abs(t.contribution) for t in explanation.top_suspicious] + [
        abs(t.contribution) for t in explanation.top_legitimate
    ]
    return max(values, default=0.0)


def _markup_note(report: EmailUrlReport) -> str:
    count = len(getattr(report, "content_indicators", ()))
    if not count:
        return ""
    return f" {count} suspicious pattern{'s' if count > 1 else ''} found in the email markup."


def assessment_text(severity: str | None) -> str:
    """Plain-language reading of the strongest indicator of a link. Never a verdict."""
    return {
        "high": "Strong warning signs: treat this link as possibly malicious and do not open it.",
        "medium": "Some warning signs: verify the sender through another channel before opening it.",
        "low": "Weak signs only: most links like this are harmless, but stay careful.",
        "info": "Very weak hints only, common in legitimate links.",
    }.get(severity or "", "No sign found by this analysis. This is not a guarantee that the link is safe.")


def url_summary(report: EmailUrlReport) -> str:
    if not report.analyses:
        return "No link found. The absence of a link does not prove an email is legitimate." + _markup_note(report)
    count = len(report.analyses)
    text = f"{count} link{'s' if count > 1 else ''} analyzed"
    if report.truncated:
        text += f" out of {report.total_unique} (remaining links are not analyzed)"
    top = report.highest_severity
    if top:
        text += f"; most severe indicator: {_severity_label(top)}"
    else:
        text += "; no indicator"
    return text + ". A suspicious link is not automatically malicious." + _markup_note(report)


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
                getattr(i, "category", "phishing"),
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
                assessment=assessment_text(top),
            )
        )
    cards.sort(key=lambda c: -SEVERITY_RANK[c.severity] if c.severity else 1)
    return cards


# --- Results panel, key indicators, recent activity ---------------------------------------


def signal_level(analysis: EmailAnalysis) -> str:
    """'high' / 'medium' / 'low' for a scored text, 'info' when there is no score.

    Never a 'safe' level: a low score only means no strong text signal.
    """
    if analysis.status != STATUS_ANALYZED or analysis.score is None:
        return "info"
    if analysis.label == LABEL_FLAGGED:
        return "high" if analysis.score >= HIGH_SIGNAL_THRESHOLD else "medium"
    return "low"


def _level_badge_text(level: str) -> str:
    return {
        "high": "High signal",
        "medium": "Medium signal",
        "low": "Low signal",
    }.get(level, "Not scored")


def key_indicators(analysis: EmailAnalysis) -> list[tuple[str, str]]:
    """(level, text) pairs for the results panel, built only from existing analysis fields."""
    if analysis.status != STATUS_ANALYZED or analysis.score is None:
        return [("info", analysis.status_message)]
    items: list[tuple[str, str]] = []
    level = signal_level(analysis)
    if analysis.label == LABEL_FLAGGED:
        items.append((level, "Wording close to spam or phishing training examples"))
        explanation = analysis.explanation
        if explanation is not None and explanation.top_suspicious:
            terms = ", ".join(t.term for t in explanation.top_suspicious[:3])
            items.append(("medium", f"Most suspicious terms: {terms}"))
    else:
        items.append(("info", "No strong text signal (not a clean bill of health)"))
    report = analysis.url_report
    rows = web_attack_rows(report)
    present = [(cat, rows[cat][0]["severity"]) for cat in CATEGORY_ORDER if rows[cat]]
    if present:
        for cat, severity in present:
            level_name = severity if severity in _LEVEL_COLORS else "info"
            items.append((level_name, f"{CATEGORY_LABELS[cat]} pattern in links or markup ({_severity_label(severity)} severity)"))
    elif not report.analyses:
        items.append(("info", "No link found in the text"))
    else:
        items.append(("info", "Links parsed: no indicator"))
    for warning in analysis.warnings:
        items.append(("low", str(warning)))
    return items[:MAX_INDICATORS]


def _level_color(level: str) -> str:
    return _LEVEL_COLORS.get(level, _LEVEL_COLORS["info"])


def results_panel_html(analysis: EmailAnalysis | None) -> str:
    """Dark 'Analysis Results' panel: score ring, level badge, key indicators."""
    title = '<div class="sm-results-title">Analysis Results</div>'
    if analysis is None:
        return (
            f'<div class="sm-results">{title}'
            '<div class="sm-ind"><span class="sm-dot sm-dot-info"></span>'
            '<span>No analysis yet. Paste an email and select Analyze.</span></div></div>'
        )
    level = signal_level(analysis)
    color = _level_color(level)
    if analysis.score is None:
        pct, value = 0.0, "n/a"
    else:
        pct = max(0.0, min(100.0, float(analysis.score) * 100.0))
        value = f"{analysis.score:.2f}"
    label = html.escape(analysis.label or "No score", quote=True) if level != "info" else "No score"
    rows = "".join(
        f'<div class="sm-ind"><span class="sm-dot sm-dot-{html.escape(lv, quote=True)}"></span>'
        f"<span>{html.escape(text, quote=True)}</span></div>"
        for lv, text in key_indicators(analysis)
    )
    if level in ("high", "medium"):
        foot = "Triage aid, not a verdict. Verify the sender through another channel and open no link."
    elif level == "low":
        foot = "No strong text signal. This is not a guarantee: a malicious email can slip through."
    else:
        foot = "No score was produced for this text."
    return (
        f'<div class="sm-results">{title}'
        f'<div class="sm-results-top">'
        f'<div class="sm-ring" style="background:conic-gradient({color} {pct:.1f}%,rgba(255,255,255,0.14) 0)">'
        f'<div class="sm-ring-in"><span class="sm-ring-value">{html.escape(value, quote=True)}</span>'
        f'<span class="sm-ring-label">Model score</span></div></div>'
        f"<div>"
        f'<span class="sm-badge sm-badge-{level}">{_level_badge_text(level)}</span>'
        f'<div class="sm-result-label" style="color:{color}">{label}</div>'
        f'<div class="sm-results-sub">Uncalibrated score, threshold {DECISION_THRESHOLD}</div>'
        f"</div></div>"
        f'<div class="sm-results-sec">Key Indicators</div>{rows}'
        f'<div class="sm-results-foot">{html.escape(foot, quote=True)}</div>'
        f"</div>"
    )


def activity_entry(analysis: EmailAnalysis, now: datetime) -> dict:
    """What is remembered of a run: a label, a level and a time. Never the text itself."""
    level = signal_level(analysis)
    if level == "info":
        name = "Not scored"
    else:
        name = analysis.label
    return {"label": name, "level": level, "ts": now}


def _ago(delta_seconds: float) -> str:
    seconds = max(0, int(delta_seconds))
    if seconds < 60:
        return "just now"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} h ago"
    return f"{hours // 24} d ago"


def recent_activity_html(entries: list[dict], now: datetime) -> str:
    title = '<div class="sm-activity-title">Recent Activity</div>'
    if not entries:
        return f'<div class="sm-activity">{title}<div class="sm-act-empty">No analysis yet in this session.</div></div>'
    rows = []
    for entry in entries[:MAX_ACTIVITY]:
        level = entry.get("level", "info")
        if level not in _LEVEL_COLORS:
            level = "info"
        name = html.escape(str(entry.get("label", "")), quote=True)
        when = html.escape(_ago((now - entry["ts"]).total_seconds()), quote=True)
        rows.append(
            f'<div class="sm-act-row"><span class="sm-dot sm-dot-{level}"></span>'
            f'<span class="sm-act-name">{name}</span><span class="sm-act-time">{when}</span></div>'
        )
    return f'<div class="sm-activity">{title}{"".join(rows)}</div>'


# --- Page chrome ---------------------------------------------------------------------------


def sidebar_brand_html() -> str:
    return f'<div class="sm-brand">{icon_svg("shield_check", 28)}<span>SecureMail</span></div>'


def sidebar_badge_html() -> str:
    return (
        f'<div class="sm-stay">{icon_svg("shield_check", 24)}'
        '<div><div class="sm-stay-title">Stay Secure</div>'
        '<div class="sm-stay-sub">Think before you click.</div></div></div>'
    )


def user_chip_html() -> str:
    name = html.escape(USER_NAME, quote=True)
    initial = html.escape(USER_NAME[:1].upper(), quote=True)
    return f'<div class="sm-topbar"><div class="sm-user"><span class="sm-avatar">{initial}</span><span>{name}</span></div></div>'


# (title, text) entries the search box looks through; they mirror the educational guide.
TIP_ENTRIES: tuple[tuple[str, str], ...] = (
    ("Phishing vs. spam", "Spam is high-volume unsolicited mail sent broadly. Phishing relies on pretext and impersonation (banks, helpdesks, couriers) to capture credentials, MFA prompts, or payments."),
    ("Manufactured urgency", "24-hour lockouts, account closures, or penalty threats pushing rushed clicks."),
    ("Lookalike origins", "Friendly sender names paired with unfamiliar domains or typosquatted spellings."),
    ("Odd destinations", "Raw IP addresses, shorteners, unexpected ports, or login forms off the main site."),
    ("Credential or token bait", "Requests to re-enter passwords, recovery codes, or billing details via email."),
    ("Bypass email links", "Open a clean browser window and go to the known domain or app manually."),
    ("Check via a second channel", "Confirm payment or security changes by phone or an existing contact."),
    ("Read the host right-to-left", "In auth.example.evil[.]com, the registered domain is evil[.]com."),
    ("Harden sign-in", "Use passkeys or hardware keys where supported, and report suspicious mail internally."),
)


def _matches(query: str, haystack: str) -> bool:
    words = query.lower().split()
    text = haystack.lower()
    return bool(words) and all(word in text for word in words)


def search_tips(query: str, limit: int = 5) -> list[tuple[str, str]]:
    return [entry for entry in TIP_ENTRIES if _matches(query, f"{entry[0]} {entry[1]}")][:limit]


def search_samples(query: str, samples: dict, limit: int = 5) -> list[str]:
    """Ids of the sample emails whose id or subject contain every word of the query."""
    found = [
        sample_id
        for sample_id, sample in samples.items()
        if _matches(query, f"{sample_id} {sample.get('subject', '')}")
    ]
    return found[:limit]


def tip_hits_html(entries: list[tuple[str, str]]) -> str:
    hits = "".join(
        f'<div class="sm-search-hit"><strong>{html.escape(title, quote=True)}</strong>{html.escape(text, quote=True)}</div>'
        for title, text in entries
    )
    return f'<div class="sm-search-title">Tips</div>{hits}' if hits else ""


def hero_html(title: str, subtitle: str, status: str | None = None) -> str:
    """Page header: title, one-line subtitle and an optional status pill."""
    t = html.escape(title, quote=True)
    s = html.escape(subtitle, quote=True)
    pill = ""
    if status:
        pill = f'<span class="sm-status"><span class="sm-status-dot"></span>{html.escape(status, quote=True)}</span>'
    return f'<div class="sm-page-head"><div><h1>{t}</h1><p>{s}</p></div>{pill}</div>'


def topic_cards_html() -> str:
    """The three short educational cards shown at the top of the dashboard."""
    return (
        '<div class="sm-topics">'
        f'<div class="sm-topic sm-topic-blue"><div class="sm-topic-icon">{icon_svg("mail", 22)}</div>'
        '<div><h3>Phishing vs. Spam</h3><p>Phishing targets you with impersonation, while spam is mostly unwanted bulk content.</p></div></div>'
        f'<div class="sm-topic sm-topic-red"><div class="sm-topic-icon">{icon_svg("alert", 22)}</div>'
        '<div><h3>Red Flags</h3><p>Urgent language, suspicious links, or requests for credentials are common warning signs.</p></div></div>'
        f'<div class="sm-topic sm-topic-green"><div class="sm-topic-icon">{icon_svg("shield_check", 22)}</div>'
        '<div><h3>Safer Next Steps</h3><p>Verify the sender, avoid clicking unknown links, and report suspicious emails.</p></div></div>'
        '</div>'
    )


def tool_title_html(text: str = "Phishing Detection Tool") -> str:
    return f'<div class="sm-tool-title">{icon_svg("search", 20)}<span>{html.escape(text, quote=True)}</span></div>'


def quick_tips_html() -> str:
    return (
        '<div class="sm-tips-card">'
        '<div class="sm-tips-title">Quick Tips</div>'
        '<div class="sm-tip-item"><span class="sm-tip-check">✓</span><span>Be suspicious of urgent requests.</span></div>'
        '<div class="sm-tip-item"><span class="sm-tip-check">✓</span><span>Avoid clicking unknown links.</span></div>'
        '<div class="sm-tip-item"><span class="sm-tip-check">✓</span><span>Verify the sender via a second channel.</span></div>'
        '</div>'
    )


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
        return (
            f'<div class="pd-card">'
            f'<div class="pd-card-label">Model score (uncalibrated)</div>'
            f'<div class="pd-card-value"><strong>{label}</strong></div>'
            f'</div>'
        )
    pct = max(0.0, min(100.0, float(analysis.score) * 100.0))
    tick_pct = DECISION_THRESHOLD * 100.0
    return (
        f'<div class="pd-card">'
        f'<div class="pd-card-label">Model score (uncalibrated)</div>'
        f'<div class="pd-card-value"><strong>{label}</strong></div>'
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
        f'<div class="pd-card-label">Vocabulary coverage</div>'
        f'<div class="pd-card-value"><strong>{pct}</strong></div>'
        f'<p>{detail}</p>'
        f'</div>'
    )


def links_card_html(report: EmailUrlReport) -> str:
    top = report.highest_severity
    if not report.analyses and not top:
        return (
            '<div class="pd-card">'
            '<div class="pd-card-label">Link inspection</div>'
            '<div class="pd-card-value">No link found.</div>'
            '</div>'
        )
    if not top:
        return (
            '<div class="pd-card">'
            '<div class="pd-card-label">Link inspection</div>'
            '<div class="pd-card-value">No indicator.</div>'
            '</div>'
        )
    chip = severity_chip_html(top, _severity_label(top))
    return (
        f'<div class="pd-card">'
        f'<div class="pd-card-label">Link inspection</div>'
        f'<div class="pd-card-value">Most severe indicator: {chip}</div>'
        f'</div>'
    )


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
            f'<span class="pd-term-name">{term_esc}</span>'
            f'<div class="pd-term-bar-wrap"><div class="pd-term-fill pd-term-{k}" style="width:{pct:.1f}%"></div></div>'
            f'<span class="pd-term-val">{weight_esc}</span>'
            f'</div>'
        )
    return f'<div class="pd-card"><div><strong>{t}</strong></div>{"".join(rows_html)}</div>'


def category_chip_html(category: str) -> str:
    cat = html.escape(category, quote=True)
    label = html.escape(CATEGORY_LABELS.get(category, category), quote=True)
    return f'<span class="pd-cat pd-cat-{cat}">{label}</span>'


def indicators_html(card: UrlCard) -> str:
    if not card.indicators:
        return '<div class="pd-card">No indicator.</div>'
    parts = []
    for ind in card.indicators:
        chip = severity_chip_html(ind.severity, ind.severity_label)
        cat = category_chip_html(ind.category)
        ind_id = html.escape(ind.id, quote=True)
        reason = html.escape(ind.reason, quote=True)
        caveat = html.escape(ind.caveat, quote=True)
        parts.append(
            f'<div class="pd-ind">{chip} {cat} <strong>{ind_id}</strong>: {reason} <span>Limit: {caveat}</span></div>'
        )
    return "".join(parts)


def web_attack_rows(report: EmailUrlReport) -> dict[str, list[dict]]:
    """Every indicator of the email (links and markup) grouped by category, most severe first."""
    rows: dict[str, list[dict]] = {cat: [] for cat in CATEGORY_ORDER}
    sources = [(defang(a.host or a.url), a.indicators) for a in report.analyses]
    sources.append(("email markup", getattr(report, "content_indicators", ())))
    for source, indicators in sources:
        for ind in indicators:
            category = getattr(ind, "category", "phishing")
            if category not in rows:
                continue
            rows[category].append(
                {
                    "severity": ind.severity,
                    "id": ind.id,
                    "reason": ind.reason,
                    "caveat": ind.caveat,
                    "source": _shorten(source, MAX_TITLE_CHARS),
                }
            )
    for category in rows:
        rows[category].sort(key=lambda r: -SEVERITY_RANK[r["severity"]])
    return rows


def web_attacks_html(report: EmailUrlReport) -> str:
    """One block per family (phishing, XSS-like, CSRF-like) listing what was found and where."""
    rows = web_attack_rows(report)
    blocks = []
    for category in CATEGORY_ORDER:
        items = rows[category]
        count = f"{len(items)} found" if items else "none found"
        if items:
            body = "".join(
                f'<div class="pd-ind">{severity_chip_html(r["severity"], _severity_label(r["severity"]))} '
                f'<strong>{html.escape(r["id"], quote=True)}</strong> '
                f'on {html.escape(r["source"], quote=True)}: {html.escape(r["reason"], quote=True)} '
                f'<span>Limit: {html.escape(r["caveat"], quote=True)}</span></div>'
                for r in items
            )
        else:
            body = '<div class="pd-card-label">No pattern of this family found.</div>'
        blocks.append(
            f'<div class="pd-card"><div class="pd-card-label">{category_chip_html(category)} {count}</div>{body}</div>'
        )
    return "".join(blocks)


def educational_guide_html() -> str:
    """Single-block HTML guide covering phishing vs. spam and defensive best practices."""
    return (
        '<div class="pd-sheet">'
        '<div class="pd-sheet-col">'
        '<div class="pd-sheet-num">01 / DISTINCTION</div>'
        '<h3>Phishing vs. Spam</h3>'
        '<p><strong>Spam</strong> is high-volume unsolicited mail (promotions, bulk scams, mass junk) sent broadly.</p>'
        '<p><strong>Phishing</strong> relies on pretext and impersonation (banks, helpdesks, couriers) to capture credentials, MFA prompts, or wire/card payments.</p>'
        '<p><em>Corpus caveat:</em> Public datasets such as MeAJOR / TREC lean heavily toward spam-like messages, so text scores reflect shared wording rather than proof of targeted phishing.</p>'
        '</div>'
        '<div class="pd-sheet-col">'
        '<div class="pd-sheet-num">02 / RED FLAGS</div>'
        '<h3>What Often Signals a Trap</h3>'
        '<ul>'
        '<li><strong>Manufactured urgency:</strong> 24-hour lockouts, account closures, or penalty threats pushing rushed clicks.</li>'
        '<li><strong>Lookalike origins:</strong> Friendly sender names paired with unfamiliar domains or typosquatted spellings.</li>'
        '<li><strong>Odd destinations:</strong> Raw IP addresses, shorteners, unexpected ports, or login forms off the main site.</li>'
        '<li><strong>Credential or token bait:</strong> Requests to re-enter passwords, recovery codes, or billing details via email.</li>'
        '</ul>'
        '</div>'
        '<div class="pd-sheet-col">'
        '<div class="pd-sheet-num">03 / HABITS</div>'
        '<h3>Safer Next Steps</h3>'
        '<ul>'
        '<li><strong>Bypass email links:</strong> Open a clean browser window and go to the known domain or app manually.</li>'
        '<li><strong>Check via a second channel:</strong> Confirm payment or security changes by phone or an existing contact.</li>'
        '<li><strong>Read the host right-to-left:</strong> In <code>auth.example.evil[.]com</code>, the registered domain is <code>evil[.]com</code>.</li>'
        '<li><strong>Harden sign-in:</strong> Use passkeys or hardware keys where supported, and report suspicious mail internally.</li>'
        '</ul>'
        '</div>'
        '</div>'
    )