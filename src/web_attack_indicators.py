"""Static detection of web-attack *patterns* in links and in the raw markup of an email.

Three families, all explainable and all heuristic:
- phishing tricks (link text that shows one site while the link goes to another, password
  forms inside an email, automatic redirects);
- XSS-like patterns (script tags, javascript: links, event handlers, DOM calls in an address
  or in the markup);
- CSRF-like patterns (links or automatically loaded resources that trigger a sensitive action,
  forms that post to another site, forms that submit themselves).

This module only reads text. It opens no link, renders no HTML, and never tests a website:
a match shows a shape that attacks use. It cannot prove that an email is an attack or that a
site is vulnerable. Severities are documented editorial choices, not measurements.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, unquote, urlsplit

CATEGORY_PHISHING = "phishing"
CATEGORY_XSS = "xss"
CATEGORY_CSRF = "csrf"
CATEGORY_ORDER = (CATEGORY_PHISHING, CATEGORY_XSS, CATEGORY_CSRF)
CATEGORY_LABELS = {
    CATEGORY_PHISHING: "Phishing",
    CATEGORY_XSS: "XSS-like",
    CATEGORY_CSRF: "CSRF-like",
}

MAX_MATCHES = 200  # cap per pattern, keeps the analysis fast on adversarial input

# id -> (category, severity, explanation, limit)
CATALOG: dict[str, tuple[str, str, str, str]] = {
    # --- In a link ---------------------------------------------------------------
    "double_encoding": (
        CATEGORY_XSS,
        "medium",
        "The link is encoded twice (%25xx), a trick that can hide characters from simple filters.",
        "Some redirect and tracking services encode links twice legitimately.",
    ),
    "url_script_tag": (
        CATEGORY_XSS,
        "high",
        "The link carries a <script> tag, the typical payload of a reflected XSS attempt.",
        "Security scanners and developers produce such links too; the link alone does not "
        "show that the target site is vulnerable.",
    ),
    "url_script_scheme": (
        CATEGORY_XSS,
        "high",
        "The link carries a javascript: or data:text/html payload that would run code "
        "if a site reflected it unsafely.",
        "Does not show that the target site is vulnerable.",
    ),
    "url_event_handler": (
        CATEGORY_XSS,
        "medium",
        "The link carries an HTML event handler (such as onerror=) in its address, a common XSS payload shape.",
        "Rare in normal links, but some tools and test pages generate it.",
    ),
    "url_dom_sink": (
        CATEGORY_XSS,
        "medium",
        "The link contains script fragments (document.cookie, eval(, alert(...) typical of XSS payloads.",
        "Technical documentation and code-sharing links can contain the same words.",
    ),
    "url_markup_injection": (
        CATEGORY_XSS,
        "medium",
        "The link contains HTML tags (<img>, <iframe>, <svg>...) in its address.",
        "Search or preview links may carry markup as plain text.",
    ),
    "csrf_sensitive_action": (
        CATEGORY_CSRF,
        "medium",
        "The link seems to trigger a sensitive action (transfer, delete, password change...) "
        "straight from its address, with no visible anti-forgery token parameter.",
        "Legitimate emails contain action links, the token may not be visible in the address and "
        "the site may ask for a confirmation. The tool cannot check this.",
    ),
    "csrf_money_params": (
        CATEGORY_CSRF,
        "high",
        "The link carries both an amount and a destination (account, recipient...) in its "
        "parameters, the shape of a forged payment request.",
        "Some shop and payment links use similar parameter names.",
    ),
    # --- In the email markup -----------------------------------------------------
    "html_script_tag": (
        CATEGORY_XSS,
        "high",
        "The email markup contains a <script> tag. Mail clients normally block scripts, "
        "so its presence is unusual.",
        "Can come from the copied source of a web page rather than from a real email.",
    ),
    "html_event_handler": (
        CATEGORY_XSS,
        "medium",
        "An HTML tag carries an event handler (onload=, onerror=...) that would run script.",
        "Some templates contain harmless handlers; most mail clients strip them.",
    ),
    "html_script_scheme": (
        CATEGORY_XSS,
        "high",
        "A link or attribute uses javascript: or data:text/html, which runs code when opened.",
        "A pasted page source from a real site can contain such links.",
    ),
    "html_embed_tag": (
        CATEGORY_XSS,
        "medium",
        "The markup embeds external content (<iframe>, <object>, <embed>).",
        "Rare in legitimate emails, but some newsletters and tools use it.",
    ),
    "html_meta_refresh": (
        CATEGORY_PHISHING,
        "medium",
        "The markup contains a meta refresh, which redirects the reader to another page automatically.",
        "Very rare in email; more common in web pages.",
    ),
    "html_password_form": (
        CATEGORY_PHISHING,
        "high",
        "The email contains a form with a password field: a legitimate service does not "
        "ask for a password inside an email.",
        "The saved page of a real site would contain one as well.",
    ),
    "html_external_form": (
        CATEGORY_CSRF,
        "medium",
        "The email contains a form that sends data to an external address.",
        "Surveys and some newsletters use forms; most mail clients disable them.",
    ),
    "html_autosubmit_form": (
        CATEGORY_CSRF,
        "high",
        "A form seems to submit itself automatically (a script calls submit()), "
        "the classic way to forge a request without a click.",
        "Needs a client that runs scripts, which mail clients normally block.",
    ),
    "html_sensitive_resource": (
        CATEGORY_CSRF,
        "high",
        "An image, frame or other automatically loaded resource points to a sensitive action "
        "address (transfer, delete...): opening the email alone would send the request.",
        "Only works if the reader is signed in on the target site, many sites block it and "
        "mail clients often block remote content.",
    ),
    "link_text_mismatch": (
        CATEGORY_PHISHING,
        "high",
        "The visible text of a link shows one website while the link goes to another.",
        "The tracking links of legitimate newsletters also do this.",
    ),
}


@dataclass(frozen=True)
class Finding:
    id: str
    detail: str = ""


# --- Patterns ---------------------------------------------------------------------

_SCHEME_RE = re.compile(r"(?i)^https?://")
_DOUBLE_ENCODING_RE = re.compile(r"(?i)%25[0-9a-f]{2}")

_SCRIPT_TAG_RE = re.compile(r"(?i)<\s*/?\s*script\b")
_SCRIPT_SCHEME_RE = re.compile(r"(?i)\b(?:javascript|vbscript):\S|\bdata\s*:\s*text/html")
_SCRIPT_SCHEME_ATTR_RE = re.compile(
    r"(?i)\b(?:href|src|action|formaction|data)\s*=\s*[\"']?\s*(?:javascript|vbscript)\s*:"
)
_URL_EVENT_RE = re.compile(
    r"(?i)(?:^|[\s\"'/<>;&?=])on(?:error|load|click|focus|blur|submit|change|toggle|"
    r"mouse[a-z]+|key[a-z]+|pointer[a-z]+|animation[a-z]+)\s*="
)
_DOM_SINK_RE = re.compile(
    r"(?i)document\s*\.\s*(?:cookie|location|write|domain)|window\s*\.\s*location|"
    r"\beval\s*\(|\balert\s*\(|\bprompt\s*\(|fromcharcode|\.innerhtml|\batob\s*\("
)
_URL_MARKUP_RE = re.compile(
    r"(?i)<\s*(?:iframe|img|svg|body|object|embed|link|meta|style|form|input|details|video|audio|math)\b"
)

_SENSITIVE_ACTION_RE = re.compile(
    r"(?i)(?:^|[/_.\-=&?])("
    r"transfer|withdraw|send[-_]?money|wire|delete|remove|log[-_]?out|sign[-_]?out|"
    r"change[-_]?(?:password|pass|email|phone)|set[-_]?password|"
    r"add[-_]?(?:user|admin|payee|beneficiary|card)|grant|disable[-_]?(?:2fa|mfa)|"
    r"close[-_]?account|delete[-_]?account|"
    r"confirm[-_]?(?:payment|transfer|order|purchase)|approve[-_]?(?:payment|request)"
    r")(?:$|[/_.\-=&?])"
)
_TOKEN_PARAM_RE = re.compile(r"(?i)(?:csrf|xsrf|token|nonce|authenticity|signature|hmac|^sig$|^state$|^_t$)")
_AMOUNT_PARAMS = frozenset({"amount", "amt", "sum"})
_DESTINATION_PARAMS = frozenset(
    {"to", "recipient", "payee", "beneficiary", "iban", "account", "acct", "dest", "destination", "receiver"}
)

_HTML_EVENT_RE = re.compile(r"(?is)<\s*[a-z][a-z0-9-]*\b[^>]{0,500}?\s(on[a-z]{3,20})\s*=")
_HTML_EMBED_RE = re.compile(r"(?i)<\s*(iframe|object|embed|applet)\b")
_META_REFRESH_RE = re.compile(r"(?is)<\s*meta\b[^>]{0,500}?http-equiv\s*=\s*[\"']?refresh")
_FORM_RE = re.compile(r"(?is)<\s*form\b([^>]{0,500})>(.{0,3000}?)(?:<\s*/\s*form\s*>|$)")
_ACTION_RE = re.compile(r"(?is)\baction\s*=\s*[\"']?([^\"'\s>]+)")
_PASSWORD_INPUT_RE = re.compile(r"(?is)<\s*input\b[^>]{0,300}?\btype\s*=\s*[\"']?password")
_SUBMIT_CALL_RE = re.compile(r"(?i)\.submit\s*\(|onload\s*=[^>]{0,200}submit")
_RESOURCE_TAG_RE = re.compile(r"(?is)<\s*(img|iframe|script|link|video|audio|source|embed|object)\b([^>]{0,500})>")
_SRC_RE = re.compile(r"(?is)\b(?:src|href|data)\s*=\s*[\"']?([^\"'\s>]+)")
_ANCHOR_RE = re.compile(r"(?is)<\s*a\b([^>]{0,500})>(.{0,300}?)<\s*/\s*a\s*>")
_HREF_RE = re.compile(r"(?is)\bhref\s*=\s*[\"']?([^\"'\s>]+)")
_TAG_RE = re.compile(r"<[^>]{0,500}>")
_VISIBLE_DOMAIN_RE = re.compile(
    r"(?i)^\s*(?:https?://)?(?:www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,})(?:[/:?#]\S*)?\s*$"
)

_SECOND_LEVELS = frozenset({"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"})


# --- Helpers ----------------------------------------------------------------------


def _decode_repeatedly(value: str, rounds: int = 3) -> str:
    for _ in range(rounds):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    return value


def registered_domain(host: str) -> str:
    """Approximation of the registered domain (no public suffix list)."""
    labels = host.lower().rstrip(".").split(".")
    size = 2
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVELS and len(labels[-1]) == 2:
        size = 3
    return ".".join(labels[-min(size, len(labels)):])


def _host_of(value: str) -> str | None:
    try:
        parts = urlsplit(value if "://" in value else "http://" + value)
        return parts.hostname
    except ValueError:
        return None


def _query_names(query: str) -> set[str]:
    try:
        return {name.lower() for name, _ in parse_qsl(query, keep_blank_values=True)}
    except ValueError:
        return set()


def _sensitive_action(path: str, query: str) -> str | None:
    match = _SENSITIVE_ACTION_RE.search(f"{path}?{query}")
    return match.group(1).lower() if match else None


def _has_token(query: str) -> bool:
    return any(_TOKEN_PARAM_RE.search(name) for name in _query_names(query))


def _has_money_params(query: str) -> bool:
    names = _query_names(query)
    return bool(names & _AMOUNT_PARAMS) and bool(names & _DESTINATION_PARAMS)


class _Found:
    """Collect findings, one per id (the first detail wins)."""

    def __init__(self) -> None:
        self._items: dict[str, Finding] = {}

    def add(self, finding_id: str, detail: str = "") -> None:
        self._items.setdefault(finding_id, Finding(finding_id, detail))

    def result(self) -> list[Finding]:
        return list(self._items.values())


# --- Patterns in one link ---------------------------------------------------------


def url_findings(url: str) -> list[Finding]:
    """XSS-like and CSRF-like patterns in the address of one link. Never raises."""
    if not isinstance(url, str) or not url:
        return []
    try:
        parts = urlsplit(url if _SCHEME_RE.match(url) else "http://" + url)
        path, query, fragment = parts.path, parts.query, parts.fragment
    except ValueError:
        return []
    found = _Found()
    raw_tail = f"{path}?{query}#{fragment}"
    if _DOUBLE_ENCODING_RE.search(raw_tail):
        found.add("double_encoding")
    decoded = _decode_repeatedly(raw_tail)
    if _SCRIPT_TAG_RE.search(decoded):
        found.add("url_script_tag")
    if _SCRIPT_SCHEME_RE.search(decoded):
        found.add("url_script_scheme")
    if _URL_EVENT_RE.search(decoded):
        found.add("url_event_handler")
    if _DOM_SINK_RE.search(decoded):
        found.add("url_dom_sink")
    if _URL_MARKUP_RE.search(decoded):
        found.add("url_markup_injection")
    decoded_path = _decode_repeatedly(path)
    decoded_query = _decode_repeatedly(query)
    action = _sensitive_action(decoded_path, decoded_query)
    if action and not _has_token(query):
        found.add("csrf_sensitive_action", action)
    if _has_money_params(query):
        found.add("csrf_money_params")
    return found.result()


# --- Patterns in the raw email markup ---------------------------------------------


def markup_findings(text) -> list[Finding]:
    """Patterns in the raw text/HTML of an email (not in a single link). Never raises."""
    if not isinstance(text, str) or not text.strip():
        return []
    found = _Found()

    if _SCRIPT_TAG_RE.search(text):
        found.add("html_script_tag")
    scheme = _SCRIPT_SCHEME_ATTR_RE.search(text) or _SCRIPT_SCHEME_RE.search(text)
    if scheme:
        found.add("html_script_scheme")
    event = _HTML_EVENT_RE.search(text)
    if event:
        found.add("html_event_handler", event.group(1).lower())
    embed = _HTML_EMBED_RE.search(text)
    if embed:
        found.add("html_embed_tag", f"<{embed.group(1).lower()}>")
    if _META_REFRESH_RE.search(text):
        found.add("html_meta_refresh")

    forms = list(_FORM_RE.finditer(text))[:MAX_MATCHES]
    for form in forms:
        attrs, body = form.group(1), form.group(2)
        if _PASSWORD_INPUT_RE.search(body):
            found.add("html_password_form")
        action = _ACTION_RE.search(attrs)
        if action and _SCHEME_RE.match(action.group(1)):
            host = _host_of(action.group(1))
            found.add("html_external_form", host or "")
    if forms and _SUBMIT_CALL_RE.search(text):
        found.add("html_autosubmit_form")

    for tag in list(_RESOURCE_TAG_RE.finditer(text))[:MAX_MATCHES]:
        source = _SRC_RE.search(tag.group(2))
        if not source:
            continue
        try:
            parts = urlsplit(source.group(1))
        except ValueError:
            continue
        path, query = _decode_repeatedly(parts.path), _decode_repeatedly(parts.query)
        if _sensitive_action(path, query) or _has_money_params(parts.query):
            found.add("html_sensitive_resource", f"<{tag.group(1).lower()}>")

    for anchor in list(_ANCHOR_RE.finditer(text))[:MAX_MATCHES]:
        href = _HREF_RE.search(anchor.group(1))
        if not href:
            continue
        visible = _VISIBLE_DOMAIN_RE.match(_TAG_RE.sub("", anchor.group(2)))
        target_host = _host_of(href.group(1))
        if not visible or not target_host or not _SCHEME_RE.match(href.group(1)):
            continue
        shown, real = registered_domain(visible.group(1)), registered_domain(target_host)
        if shown != real:
            found.add("link_text_mismatch", f"shows {shown}, goes to {real}")
    return found.result()