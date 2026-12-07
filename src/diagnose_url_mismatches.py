"""Diagnostic: why does the extractor differ from the naive split on some rows?

Prints only aggregated categories and "shapes" (letters replaced by `a`, digits by `0`):
never a real link. Also prints the context of the brands detected by the
`brand_in_subdomain` indicator.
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

CAT_COLLISION = "duplicate collision after normalization"
CAT_LOST = "link lost by the extractor"

_SCHEME_PREFIX = re.compile(r"(?i)^(?:https?://|www\.)")


def shape(text: str, limit: int = 30) -> str:
    """Shape of a text: letters -> a, digits -> 0 (the http(s):// or www. prefix is kept)."""
    prefix = ""
    match = _SCHEME_PREFIX.match(text)
    if match:
        prefix, text = match.group(0).lower(), text[match.end():]
    text = re.sub(r"[^\W\d_]+", "a", text)  # suites de lettres
    text = re.sub(r"\d+", "0", text)
    return (prefix + text)[:limit]


def analyse_row(urls_text: str) -> tuple[Counter, Counter, Counter]:
    """Return (categories, shapes of the cut link endings, shapes of the lost links)."""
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
        match = max(candidates, key=len, default=None)  # the longest prefix: deterministic
        if match:
            categories[f"extractor cuts before character {naive[len(match)]!r}"] += 1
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
            continue  # already counted above
        container = next((t for t in tokens if extra in t and t != extra), None)
        if container:
            prefix = container[: container.index(extra)]
            categories[f"link embedded in a longer item (preceded by {prefix[-1:]!r})"] += 1
        else:
            categories["extracted link absent from the naive split (no equivalent)"] += 1
    return categories, suffix_shapes, lost_shapes


def categorize_row(urls_text: str) -> Counter:
    """Difference categories only (see `analyse_row`)."""
    return analyse_row(urls_text)[0]


def brand_hits(urls_text: str) -> Counter:
    """Brands detected, with where they appear (subdomain or main domain)."""
    hits: Counter = Counter()
    for analysis in analyze_email_urls(urls_text).analyses:
        if not any(i.id == "brand_in_subdomain" for i in analysis.indicators):
            continue
        subdomains, registered = _split_host(analysis.host)
        subdomain_tokens = {t for label in subdomains for t in label.split("-")}
        for brand in _matching_brands(subdomains, registered):
            where = "subdomain" if brand in subdomain_tokens else "main domain"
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
    print(f"Sample: {len(df)} rows (cap {MAX_URLS} links, capped rows excluded)")
    _print_counter("Difference categories (number of links):", result["categories"], 15)
    _print_counter("Shapes of the cut part (a = letters, 0 = digits):", result["suffix_shapes"], 15)
    _print_counter("Shapes of the lost links:", result["lost_shapes"], 15)
    for label in (0, 1):
        _print_counter(f"Brands detected, label {label} (links, not emails):", result["brands"][label], 12)


if __name__ == "__main__":
    main()
