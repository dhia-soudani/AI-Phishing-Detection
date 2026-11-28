"""Diagnostic : pourquoi l'extracteur diffère-t-il de la découpe naïve sur certaines lignes ?

Affiche uniquement des catégories agrégées et des « formes » (lettres remplacées par `a`,
chiffres par `0`) : jamais un lien réel. Affiche aussi le contexte des marques détectées
par l'indicateur `brand_in_subdomain`.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from src.threat_intelligence import (
    MAX_URLS,
    _matching_brands,
    _split_host,
    analyze_email_urls,
    extract_urls,
)
from src.validate_url_extraction import compare_row, load_sample

CAT_COLLISION = "collision de doublons après normalisation"
CAT_LOST = "lien perdu par l'extracteur"

_SCHEME_PREFIX = re.compile(r"(?i)^(?:https?://|www\.)")


def shape(text: str, limit: int = 30) -> str:
    """Forme d'un texte : lettres -> a, chiffres -> 0 (le préfixe http(s):// ou www. est gardé)."""
    prefix = ""
    match = _SCHEME_PREFIX.match(text)
    if match:
        prefix, text = match.group(0).lower(), text[match.end():]
    text = re.sub(r"[^\W\d_]+", "a", text)  # suites de lettres
    text = re.sub(r"\d+", "0", text)
    return (prefix + text)[:limit]


def analyse_row(urls_text: str) -> tuple[Counter, Counter, Counter]:
    """Renvoie (catégories, formes des fins de lien coupées, formes des liens perdus)."""
    categories: Counter = Counter()
    suffix_shapes: Counter = Counter()
    lost_shapes: Counter = Counter()

    expected, extracted, capped = compare_row(urls_text)
    if capped or expected == extracted:
        return categories, suffix_shapes, lost_shapes

    naive_only = expected - extracted
    extracted_only = extracted - expected
    tokens = urls_text.split()

    for naive in naive_only:
        candidates = [e for e in extracted_only if naive.startswith(e) and len(naive) > len(e)]
        match = max(candidates, key=len, default=None)  # le préfixe le plus long : déterministe
        if match:
            categories[f"extracteur coupe avant le caractère {naive[len(match)]!r}"] += 1
            suffix_shapes[shape(naive[len(match):], 12)] += 1
            continue
        normalized, _ = extract_urls(naive)
        if normalized and normalized[0] in extracted:
            categories[CAT_COLLISION] += 1
        else:
            categories[CAT_LOST] += 1
            lost_shapes[shape(naive, 50)] += 1

    for extra in extracted_only:
        if any(naive.startswith(extra) and len(naive) > len(extra) for naive in naive_only):
            continue  # déjà compté ci-dessus
        container = next((t for t in tokens if extra in t and t != extra), None)
        if container:
            prefix = container[: container.index(extra)]
            categories[f"lien intégré dans un élément plus long (précédé de {prefix[-1:]!r})"] += 1
        else:
            categories["lien extrait absent de la découpe naïve (sans équivalent)"] += 1
    return categories, suffix_shapes, lost_shapes


def categorize_row(urls_text: str) -> Counter:
    """Catégories d'écart seulement (voir `analyse_row`)."""
    return analyse_row(urls_text)[0]


def brand_hits(urls_text: str) -> Counter:
    """Marques détectées, avec l'endroit où elles apparaissent (sous-domaine ou domaine principal)."""
    hits: Counter = Counter()
    for analysis in analyze_email_urls(urls_text).analyses:
        if not any(i.id == "brand_in_subdomain" for i in analysis.indicators):
            continue
        subdomains, registered = _split_host(analysis.host)
        subdomain_tokens = {t for label in subdomains for t in label.split("-")}
        for brand in _matching_brands(subdomains, registered):
            where = "sous-domaine" if brand in subdomain_tokens else "domaine principal"
            hits[f"{brand} ({where})"] += 1
    return hits


def run(df: pd.DataFrame) -> dict:
    result = {
        "categories": Counter(),
        "suffix_shapes": Counter(),
        "lost_shapes": Counter(),
        "brands": {0: Counter(), 1: Counter()},
    }
    for urls_text, label in zip(df["urls"], df["label"]):
        categories, suffixes, lost = analyse_row(urls_text)
        result["categories"] += categories
        result["suffix_shapes"] += suffixes
        result["lost_shapes"] += lost
        result["brands"][int(label)] += brand_hits(urls_text)
    return result


def _print_counter(title: str, counter: Counter, top: int) -> None:
    print(f"\n{title}")
    for name, count in counter.most_common(top):
        print(f"  {count:5d}  {name}")


def main() -> None:
    df = load_sample(20000)
    result = run(df)
    print(f"Échantillon : {len(df)} lignes (plafond {MAX_URLS} liens, lignes plafonnées exclues)")
    _print_counter("Catégories d'écart (nombre de liens) :", result["categories"], 15)
    _print_counter("Formes de la partie coupée (a = lettres, 0 = chiffres) :", result["suffix_shapes"], 15)
    _print_counter("Formes des liens perdus :", result["lost_shapes"], 15)
    for label in (0, 1):
        _print_counter(f"Marques détectées, label {label} (liens, pas emails) :", result["brands"][label], 12)


if __name__ == "__main__":
    main()
