"""Analyse statique des URLs d'un email : extraction et indicateurs explicables.

Ce module ne fait que lire du texte. Il n'ouvre aucun lien, ne résout aucun nom
de domaine et n'utilise aucune bibliothèque réseau. Il doit être appelé sur le
texte BRUT de l'email (pas sur la sortie de `prepare_text`, qui masque les liens).

Les gravités et les listes (marques, raccourcisseurs, extensions) sont des choix
éditoriaux documentés, pas des mesures : voir `results/` pour les limites.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

MAX_URLS = 50
LONG_URL_CHARS = 100

SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3}
SEVERITY_LABELS_FR = {"info": "info", "low": "faible", "medium": "moyenne", "high": "élevée"}

# --- Listes locales (choix éditoriaux, volontairement courtes) -------------------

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

# Marques dont le nom est aussi un mot courant : cherchées seulement comme sous-domaine exact
# (« orange.exemple.net »), jamais dans un nom à tirets (« orange-county-... »).
AMBIGUOUS_BRANDS = frozenset({"orange"})

# Domaines principaux légitimes connus qui contiennent un nom de marque (liste non exhaustive).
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

# Secondes niveaux courants (approximation de la liste des suffixes publics).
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

# --- Catalogue des indicateurs : id -> (gravité, explication, limite) ------------

_CATALOG: dict[str, tuple[str, str, str]] = {
    "ip_host": (
        "high",
        "L'adresse du site est une adresse IP et non un nom de domaine.",
        "Certains services internes ou de test légitimes utilisent une adresse IP.",
    ),
    "userinfo_at": (
        "high",
        "Le lien contient un « @ » avant le site : ce qui précède le « @ » est ignoré "
        "par le navigateur, et peut imiter un autre site.",
        "Très rare dans les liens légitimes, mais pas impossible.",
    ),
    "punycode_idn": (
        "medium",
        "Le nom de domaine utilise des caractères internationaux ou un codage « xn-- », "
        "qui peuvent imiter visuellement un autre nom.",
        "Des noms de domaine internationaux légitimes existent.",
    ),
    "url_shortener": (
        "medium",
        "Le lien passe par un service de raccourcissement qui masque la destination réelle.",
        "L'usage de raccourcisseurs est courant dans des messages légitimes.",
    ),
    "brand_in_subdomain": (
        "medium",
        "Le nom d'une marque connue apparaît dans le lien, mais le domaine principal "
        "n'est pas celui de cette marque.",
        "Liste de marques courte et incomplète ; l'extension (.com, .fr...) n'est pas vérifiée ; "
        "quelques domaines légitimes connus sont exclus, pas tous.",
    ),
    "encoded_host": (
        "medium",
        "Le nom du site contient des caractères codés (%xx), ce qui peut masquer son vrai nom.",
        "Rare en usage normal, mais certains outils génèrent ce format.",
    ),
    "many_subdomains": (
        "low",
        "Le nom du site comporte de nombreux niveaux de sous-domaines.",
        "Approximation sans liste officielle des suffixes ; des sites légitimes en ont beaucoup.",
    ),
    "no_https": (
        "low",
        "Le lien utilise http et non https : la connexion n'est pas chiffrée.",
        "Beaucoup de sites légitimes anciens utilisent encore http.",
    ),
    "unusual_tld": (
        "low",
        "L'extension du domaine fait partie d'une courte liste d'extensions souvent "
        "choisies pour des sites jetables.",
        "Liste subjective, non mesurée ; de nombreux sites légitimes utilisent ces extensions.",
    ),
    "nonstandard_port": (
        "low",
        "Le lien précise un port réseau inhabituel (autre que 80 ou 443).",
        "Des applications légitimes utilisent d'autres ports.",
    ),
    "redirect_param": (
        "low",
        "Le lien contient une autre adresse web dans ses paramètres (redirection possible).",
        "Les liens de suivi et de connexion légitimes font souvent cela.",
    ),
    "hyphen_heavy": (
        "info",
        "Le nom du site contient beaucoup de tirets, ou le lien est très long.",
        "Indice très faible, fréquent dans des liens légitimes.",
    ),
    "credential_words": (
        "info",
        "Le chemin du lien contient un mot lié à la connexion ou à la vérification.",
        "Ces mots sont très fréquents dans des liens légitimes.",
    ),
    "unreadable_url": (
        "low",
        "Le lien a une structure invalide et n'a pas pu être analysé.",
        "Peut venir d'une faute de frappe ou d'un texte tronqué.",
    ),
}


@dataclass(frozen=True)
class Indicator:
    id: str
    severity: str
    reason: str
    caveat: str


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

    @property
    def highest_severity(self) -> str | None:
        return _highest(a.highest_severity for a in self.analyses if a.highest_severity)


def _highest(severities) -> str | None:
    best = None
    for severity in severities:
        if best is None or SEVERITY_RANK[severity] > SEVERITY_RANK[best]:
            best = severity
    return best


def _indicator(indicator_id: str, detail: str = "") -> Indicator:
    severity, reason, caveat = _CATALOG[indicator_id]
    if detail:
        reason = f"{reason} ({detail})"
    return Indicator(indicator_id, severity, reason, caveat)


# --- Extraction -------------------------------------------------------------------


def refang(text: str) -> str:
    """Remet en forme normale les liens « défanguées » (hxxp, [.]) pour l'analyse seule."""
    for pattern, replacement in _DEFANG_SUBSTITUTIONS:
        text = pattern.sub(replacement, text)
    return text


def _strip_trailing(url: str) -> str:
    """Retire la ponctuation collée à la fin d'un lien, en gardant les parenthèses équilibrées."""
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
    """Renvoie (urls uniques dans l'ordre, nombre d'urls uniques avant plafonnement)."""
    if not isinstance(text, str) or not text.strip():
        return [], 0
    seen: dict[str, None] = {}
    for match in _URL_RE.finditer(refang(text)):
        url = _strip_trailing(match.group(0))
        if url and url not in seen:
            seen[url] = None
    unique = list(seen)
    return unique[:MAX_URLS], len(unique)


# --- Analyse d'une URL ------------------------------------------------------------


def _is_ip_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    # Formes décimale, hexadécimale ou octale acceptées par certains navigateurs.
    return bool(_NUMERIC_HOST_RE.match(host))


def _split_host(host: str) -> tuple[list[str], list[str]]:
    """Sépare (sous-domaines, domaine principal). Approximation sans liste des suffixes."""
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
    """Analyse statique d'une URL. Ne lève jamais d'exception sur une entrée mal formée."""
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
            found.append(_indicator("many_subdomains", f"{len(subdomains)} niveaux"))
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

    found.sort(key=lambda i: (-SEVERITY_RANK[i.severity], i.id))
    return UrlAnalysis(url, host, tuple(found))


def analyze_email_urls(text) -> EmailUrlReport:
    """Extrait et analyse les URLs d'un email (texte brut). Aucun accès réseau."""
    urls, total_unique = extract_urls(text)
    analyses = tuple(analyze_url(u) for u in urls)
    return EmailUrlReport(analyses, total_unique, truncated=total_unique > len(urls))
