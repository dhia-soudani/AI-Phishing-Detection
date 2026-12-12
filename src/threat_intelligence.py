"""Static URL analysis for an email: extraction and explainable indicators.

This module only reads text. It opens no link, resolves no domain name and uses no
network library. It must be called on the RAW email text (not on the output of
`prepare_text`, which masks links).

Severities and lists (brands, shorteners, extensions) are documented editorial
choices, not measurements: see `results/` for the limits.

Web-attack patterns (XSS-like, CSRF-like, link tricks in the markup) live in
`src.web_attack_indicators` and are merged here as extra indicators with a `category`.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from src.web_attack_indicators import CATALOG as WEB_CATALOG
from src.web_attack_indicators import markup_findings, url_findings

MAX_URLS = 50
LONG_URL_CHARS = 100

SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3}
SEVERITY_LABELS = {"info": "info", "low": "low", "medium": "medium", "high": "high"}

# --- Local lists (editorial choices, deliberately short) -------------------------

SHORTENERS = frozenset(
    {
        "bit.ly", "t.co", "tinyurl.com", "goo.gl", "ow.ly", "is.gd", "buff.ly",
        "rebrand.ly", "cutt.ly", "tiny.cc", "shorturl.at", "rb.gy", "t.ly",
        "bl.ink", "lnkd.in", "s.id", "v.gd", "soo.gd",
    }
)

BRANDS = frozenset(
    {
        "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "google",
        "gmail", "amazon", "netflix", "facebook", "instagram", "whatsapp",
        "linkedin", "dropbox", "docusign", "adobe", "ebay", "dhl", "fedex",
        "coinbase", "binance", "wellsfargo", "bankofamerica", "orange", "laposte",
        "colissimo", "ameli", "impots",
    }
)

# Brands whose name is also a common word: looked up only as an exact subdomain
# ("orange.example.net"), never inside a hyphenated name ("orange-county-...").
AMBIGUOUS_BRANDS = frozenset({"orange"})

# Known legitimate registered domains that contain a brand name (not exhaustive).
BRAND_OWN_DOMAINS: dict[str, frozenset[str]] = {
    "amazon": frozenset({"media-amazon.com", "ssl-images-amazon.com", "amazon-adsystem.com"}),
    "outlook": frozenset({"office365.com", "office.com", "live.com"}),
    "google": frozenset({"google-analytics.com"}),
    "impots": frozenset({"gouv.fr"}),
}

UNUSUAL_TLDS = frozenset(
    {
        "top", "xyz", "click", "link", "work", "support", "tk", "ml", "ga", "cf",
        "gq", "zip", "mov", "rest", "monster", "buzz", "icu",
    }
)

# Common second-level labels (approximation of the public suffix list).
_SECOND_LEVELS = frozenset({"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"})

_CREDENTIAL_RE = re.compile(r"(?i)(?:log-?in|sign-?in|verify|update|secure)")
_REDIRECT_RE = re.compile(r"(?i)https?://")
_SCHEME_RE = re.compile(r"(?i)^https?://")
_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'`\x00-\x1f]+")
_NUMERIC_HOST_RE = re.compile(r"(?i)^(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+)){0,3}$")

_DEFANG_SUBSTITUTIONS = (
    (re.compile(r"(?i)\bhxxp(s?)"), r"http\1"),
    (re.compile(r"(?i)\[:\s*//\]|\[://\]"), "://"),
    (re.compile(r"\[\.\]|\(\.\)|(?i:\[dot\])"), "."),
    (re.compile(r"\[:\]"), ":"),
)

# --- Indicator catalog: id -> (severity, explanation, limit) ---------------------

_CATALOG: dict[str, tuple[str, str, str]] = {
    "ip_host": (
        "high",
        "The site address is an IP address rather than a domain name.",
        "Some legitimate internal or test services use an IP address.",
    ),
    "userinfo_at": (
        "high",
        "The link contains an \"@\" before the site: whatever precedes the \"@\" is ignored "
        "by the browser and can imitate another site.",
        "Very rare in legitimate links, but not impossible.",
    ),
    "punycode_idn": (
        "medium",
        "The domain name uses international characters or an \"xn--\" encoding, "
        "which can visually imitate another name.",
        "Legitimate internationalized domain names exist.",
    ),
    "url_shortener": (
        "medium",
        "The link goes through a URL shortening service that hides the real destination.",
        "URL shorteners are common in legitimate messages.",
    ),
    "brand_in_subdomain": (
        "medium",
        "The name of a well-known brand appears in the link, but the main domain "
        "is not that brand's.",
        "Short and incomplete brand list; the extension (.com, .fr...) is not checked; "
        "some well-known legitimate domains are excluded, not all.",
    ),
    "encoded_host": (
        "medium",
        "The site name contains encoded characters (%xx), which can hide its real name.",
        "Rare in normal use, but some tools generate this format.",
    ),
    "many_subdomains": (
        "low",
        "The site name has many subdomain levels.",
        "Approximation without the official suffix list; legitimate sites can have many.",
    ),
    "no_https": (
        "low",
        "The link uses http rather than https: the connection is not encrypted.",
        "Many older legitimate sites still use http.",
    ),
    "unusual_tld": (
        "low",
        "The domain extension is in a short list of extensions often "
        "chosen for throwaway sites.",
        "Subjective, unmeasured list; many legitimate sites use these extensions.",
    ),
    "nonstandard_port": (
        "low",
        "The link specifies an unusual network port (other than 80 or 443).",
        "Legitimate applications use other ports.",
    ),
    "redirect_param": (
        "low",
        "The link contains another web address in its parameters (possible redirection).",
        "Legitimate tracking and sign-in links often do this.",
    ),
    "hyphen_heavy": (
        "info",
        "The site name contains many hyphens, or the link is very long.",
        "Very weak hint, common in legitimate links.",
    ),
    "credential_words": (
        "info",
        "The link path contains a word related to signing in or verification.",
        "These words are very common in legitimate links.",
    ),
    "unreadable_url": (
        "low",
        "The link has an invalid structure and could not be analyzed.",
        "May come from a typo or from truncated text.",
    ),
}


@dataclass(frozen=True)
class Indicator:
    id: str
    severity: str
    reason: str
    caveat: str
    category: str = "phishing"  # "phishing", "xss" or "csrf"


@dataclass(frozen=True)
class UrlAnalysis:
    url: str
    host: str | None
    indicators: tuple[Indicator, ...]

    @property
    def highest_severity(self) -> str | None:
        return _highest(i.severity for i in self.indicators)


@dataclass(frozen=True)
class EmailUrlReport:
    analyses: tuple[UrlAnalysis, ...]
    total_unique: int
    truncated: bool
    # Patterns found in the raw markup of the email itself (not tied to one link).
    content_indicators: tuple[Indicator, ...] = ()

    @property
    def highest_severity(self) -> str | None:
        link_levels = [a.highest_severity for a in self.analyses if a.highest_severity]
        content_levels = [i.severity for i in self.content_indicators]
        return _highest(link_levels + content_levels)


def _highest(severities) -> str | None:
    best = None
    for severity in severities:
        if best is None or SEVERITY_RANK[severity] > SEVERITY_RANK[best]:
            best = severity
    return best


def _indicator(indicator_id: str, detail: str = "") -> Indicator:
    if indicator_id in _CATALOG:
        severity, reason, caveat = _CATALOG[indicator_id]
        category = "phishing"
    else:
        category, severity, reason, caveat = WEB_CATALOG[indicator_id]
    if detail:
        reason = f"{reason} ({detail})"
    return Indicator(indicator_id, severity, reason, caveat, category)


# --- Extraction -------------------------------------------------------------------


def refang(text: str) -> str:
    """Restore "defanged" links (hxxp, [.]) to normal form, for analysis only."""
    for pattern, replacement in _DEFANG_SUBSTITUTIONS:
        text = pattern.sub(replacement, text)
    return text


def _strip_trailing(url: str) -> str:
    """Remove punctuation stuck to the end of a link, keeping balanced parentheses."""
    while url:
        last = url[-1]
        if last in ".,;:!?":
            url = url[:-1]
        elif last == ")" and url.count("(") < url.count(")"):
            url = url[:-1]
        elif last == "]" and url.count("[") < url.count("]"):
            url = url[:-1]
        elif last == "}" and url.count("{") < url.count("}"):
            url = url[:-1]
        else:
            break
    return url


def extract_urls(text) -> tuple[list[str], int]:
    """Return (unique urls in order, number of unique urls before the cap)."""
    if not isinstance(text, str) or not text.strip():
        return [], 0
    seen: dict[str, None] = {}
    for match in _URL_RE.finditer(refang(text)):
        url = _strip_trailing(match.group(0))
        if url and url not in seen:
            seen[url] = None
    unique = list(seen)
    return unique[:MAX_URLS], len(unique)


# --- Analysis of a single URL ------------------------------------------------------


def _is_ip_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    # Decimal, hexadecimal or octal forms accepted by some browsers.
    return bool(_NUMERIC_HOST_RE.match(host))


def _split_host(host: str) -> tuple[list[str], list[str]]:
    """Split into (subdomains, registered domain). Approximation without the suffix list."""
    labels = host.rstrip(".").split(".")
    size = 2
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVELS and len(labels[-1]) == 2:
        size = 3
    size = min(size, len(labels))
    return labels[:-size], labels[-size:]


def _matching_brands(subdomains: list[str], registered: list[str]) -> list[str]:
    registered_label = registered[0]
    registered_domain = ".".join(registered)
    subdomain_tokens = {t for label in subdomains for t in label.split("-")}
    registered_tokens = set(registered_label.split("-"))
    found = []
    for brand in sorted(BRANDS):
        if registered_label == brand or registered_domain in BRAND_OWN_DOMAINS.get(brand, ()):
            continue
        if brand in AMBIGUOUS_BRANDS:
            matched = brand in subdomains  # sous-domaine exact seulement
        else:
            matched = brand in subdomain_tokens or brand in registered_tokens
        if matched:
            found.append(brand)
    return found


def _is_shortener(host: str) -> bool:
    return any(host == d or host.endswith("." + d) for d in SHORTENERS)


def _decoded(value: str) -> str:
    for _ in range(2):  # double encodage
        value = unquote(value)
    return value


def analyze_url(url: str) -> UrlAnalysis:
    """Static analysis of one URL. Never raises an exception on malformed input."""
    explicit_scheme = bool(_SCHEME_RE.match(url))
    try:
        parts = urlsplit(url if explicit_scheme else "http://" + url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return UrlAnalysis(url, None, (_indicator("unreadable_url"),))
    if not host:
        return UrlAnalysis(url, None, (_indicator("unreadable_url"),))

    found: list[Indicator] = []

    if "@" in parts.netloc:
        found.append(_indicator("userinfo_at"))

    if _is_ip_host(host):
        found.append(_indicator("ip_host"))
    else:
        if "%" in host:
            found.append(_indicator("encoded_host"))
        labels = host.rstrip(".").split(".")
        if any(label.startswith("xn--") for label in labels) or not host.isascii():
            found.append(_indicator("punycode_idn"))
        if _is_shortener(host):
            found.append(_indicator("url_shortener"))

        subdomains, registered = _split_host(host)
        brands = _matching_brands(subdomains, registered)
        if brands:
            found.append(_indicator("brand_in_subdomain", ", ".join(brands)))
        if len(subdomains) >= 4:
            found.append(_indicator("many_subdomains", f"{len(subdomains)} levels"))
        if labels[-1] in UNUSUAL_TLDS:
            found.append(_indicator("unusual_tld", f".{labels[-1]}"))
        if host.count("-") >= 3 or len(url) > LONG_URL_CHARS:
            found.append(_indicator("hyphen_heavy"))

    if explicit_scheme and parts.scheme == "http":
        found.append(_indicator("no_https"))
    if port is not None and port not in (80, 443):
        found.append(_indicator("nonstandard_port", f"port {port}"))
    if _REDIRECT_RE.search(_decoded(parts.query)):
        found.append(_indicator("redirect_param"))
    if _CREDENTIAL_RE.search(unquote(parts.path)):
        found.append(_indicator("credential_words"))

    # XSS-like and CSRF-like patterns in the address (see src.web_attack_indicators).
    for finding in url_findings(url):
        found.append(_indicator(finding.id, finding.detail))

    found.sort(key=lambda i: (-SEVERITY_RANK[i.severity], i.id))
    return UrlAnalysis(url, host, tuple(found))


def analyze_email_urls(text) -> EmailUrlReport:
    """Extract and analyze the URLs of an email (raw text). No network access."""
    urls, total_unique = extract_urls(text)
    analyses = tuple(analyze_url(u) for u in urls)
    content = [_indicator(f.id, f.detail) for f in markup_findings(text)]
    content.sort(key=lambda i: (-SEVERITY_RANK[i.severity], i.id))
    return EmailUrlReport(
        analyses,
        total_unique,
        truncated=total_unique > len(urls),
        content_indicators=tuple(content),
    )